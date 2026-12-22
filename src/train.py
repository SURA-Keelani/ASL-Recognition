
"""Training pipeline for ASL recognition models."""

import argparse

import tensorflow as tf

from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    CSVLogger,
)

from .config import (
    MODELS_DIR,
    RESULTS_DIR,
    EPOCHS,
    MOBILENET_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MODEL_NAMES,
)

from .utils import (
    create_directories,
    set_random_seed,
)

from .data_loader import prepare_dataset
from .models import get_model


# ==================== Training Callbacks ====================

def get_callbacks(model_name):
    """Configure training callbacks."""

    model_path = MODELS_DIR / f"{model_name}.keras"

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),

        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        CSVLogger(
            str(RESULTS_DIR / f"{model_name}_history.csv")
        )
    ]


# ==================== Model Training ====================

def train_model(model_name, dataset):
    """Train a selected model using the tf.data pipeline."""

    model_name = model_name.lower()

    tf.keras.backend.clear_session()

    set_random_seed()

    print(f"\nTraining model: {model_name.upper()}")

    model = get_model(model_name)

    model.summary()

    epochs = (
        MOBILENET_EPOCHS
        if model_name == "mobilenet"
        else EPOCHS
    )

    history = model.fit(
        dataset["train_ds"],
        validation_data=dataset["val_ds"],
        epochs=epochs,
        callbacks=get_callbacks(model_name),
        verbose=1
    )

    model_path = MODELS_DIR / f"{model_name}.keras"

    print("\nTraining completed.")
    print(f"Best model checkpoint: {model_path}")

    return model, history


# ==================== Main Pipeline ====================

def main():
    """Run the model training pipeline."""

    parser = argparse.ArgumentParser(
        description="Train ASL recognition models."
    )

    parser.add_argument(
        "--model",
        type=str.lower,
        choices=[
            name.lower() for name in MODEL_NAMES
        ] + ["all"],
        default="cnn",
        help="Select a model to train."
    )

    args = parser.parse_args()

    create_directories()

    set_random_seed()

    dataset = prepare_dataset()

    if args.model == "all":

        for model_name in MODEL_NAMES:

            train_model(model_name, dataset)

    else:

        train_model(args.model, dataset)


if __name__ == "__main__":
    main()
