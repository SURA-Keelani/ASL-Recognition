
"""Memory-efficient dataset pipeline for ASL recognition."""

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import kagglehub

from skimage.transform import resize
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

from .config import (
    TRAIN_DIR,
    DATASET_NAME,
    INPUT_SHAPE,
    NUM_CLASSES,
    LABEL_MAPPING,
    RANDOM_STATE,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    BATCH_SIZE,
    SUPPORTED_EXTENSIONS,
    SHUFFLE_BUFFER_SIZE,
    PREFETCH_BUFFER_SIZE,
    NUM_PARALLEL_CALLS,
)


# ==================== Dataset Location ====================

def get_dataset_path():
    """Locate or download the ASL Alphabet dataset."""

    def is_valid_folder(folder):
        return all(
            (folder / label).is_dir()
            for label in LABEL_MAPPING
        )

    if TRAIN_DIR.exists():

        if is_valid_folder(TRAIN_DIR):
            return TRAIN_DIR

        for folder in TRAIN_DIR.rglob("asl_alphabet_train"):
            if is_valid_folder(folder):
                return folder

    print("Downloading ASL Alphabet dataset...")

    dataset_path = Path(
        kagglehub.dataset_download(DATASET_NAME)
    )

    if is_valid_folder(dataset_path):
        return dataset_path

    for folder in dataset_path.rglob("asl_alphabet_train"):
        if is_valid_folder(folder):
            return folder

    raise FileNotFoundError(
        "ASL training dataset directory was not found."
    )


# ==================== Image Preprocessing ====================

def preprocess_image(image):
    """Resize and normalize an image."""

    image = resize(
        image,
        INPUT_SHAPE,
        anti_aliasing=True
    )

    return image.astype(np.float32)


# ==================== Collect Image Paths ====================

def load_data(folder):
    """Collect image paths and labels without loading images."""

    folder = Path(folder)

    image_paths = []
    labels = []

    for class_name, label in LABEL_MAPPING.items():

        class_dir = folder / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        for image_path in sorted(class_dir.iterdir()):

            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in SUPPORTED_EXTENSIONS
            ):
                image_paths.append(str(image_path))
                labels.append(label)

    if not image_paths:
        raise ValueError("No images were found.")

    image_paths = np.asarray(image_paths)
    labels = np.asarray(labels, dtype=np.int32)

    print(f"Total image paths: {len(image_paths)}")
    print(f"Total labels: {len(labels)}")

    return image_paths, labels


# ==================== Dataset Splitting ====================

def split_data(image_paths, labels):
    """Perform stratified train, validation, and test splitting."""

    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths,
        labels,
        test_size=1 - TRAIN_RATIO,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=TEST_RATIO / (
            VALIDATION_RATIO + TEST_RATIO
        ),
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# ==================== Label Encoding ====================

def encode_labels(labels):
    """Convert integer labels into one-hot vectors."""

    return to_categorical(
        labels,
        num_classes=NUM_CLASSES
    )


# ==================== On-Demand Image Loading ====================

def read_image(image_path):
    """Read and preprocess a single image."""

    image_path = image_path.decode("utf-8")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return preprocess_image(image)


def process_sample(image_path, label):
    """Prepare an image-label pair for TensorFlow."""

    image = tf.numpy_function(
        func=read_image,
        inp=[image_path],
        Tout=tf.float32
    )

    image.set_shape(INPUT_SHAPE)

    label = tf.one_hot(
        label,
        depth=NUM_CLASSES,
        dtype=tf.float32
    )

    label.set_shape((NUM_CLASSES,))

    return image, label


# ==================== TensorFlow Data Pipeline ====================

def create_tf_dataset(image_paths, labels, training=False):
    """Create a memory-efficient TensorFlow dataset."""

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=min(
                len(image_paths),
                SHUFFLE_BUFFER_SIZE
            ),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        process_sample,
        num_parallel_calls=NUM_PARALLEL_CALLS,
        deterministic=True
    )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        PREFETCH_BUFFER_SIZE
    )

    return dataset


# ==================== Complete Data Pipeline ====================

def prepare_dataset():
    """Prepare training, validation, and test datasets."""

    dataset_path = get_dataset_path()

    image_paths, labels = load_data(dataset_path)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data(image_paths, labels)

    train_ds = create_tf_dataset(
        X_train,
        y_train,
        training=True
    )

    val_ds = create_tf_dataset(
        X_val,
        y_val,
        training=False
    )

    test_ds = create_tf_dataset(
        X_test,
        y_test,
        training=False
    )

    print("\nDataset preparation completed.")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
