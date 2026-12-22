
"""Image prediction for ASL recognition."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from keras.models import load_model

from .config import (
    MODELS_DIR,
    CLASS_NAMES,
    MODEL_NAMES,
)

from .utils import get_top_predictions
from .data_loader import preprocess_image


# ==================== Load Trained Model ====================

def load_trained_model(model_name: str) -> tf.keras.Model:
    """Load a saved ASL recognition model."""

    model_name = model_name.lower()

    model_path = MODELS_DIR / f"{model_name}.keras"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    return load_model(
        str(model_path),
        compile=False
    )


# ==================== Image Preparation ====================

def prepare_image(image_path: str | Path) -> np.ndarray:
    """Read and preprocess an image for prediction."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    image = preprocess_image(image)

    return np.expand_dims(image, axis=0)


# ==================== Image Prediction ====================

def predict_image(
    model: tf.keras.Model,
    image_path: str | Path
) -> tuple[str, float]:
    """Predict an ASL class and its confidence score."""

    image = prepare_image(image_path)

    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    predicted_index, confidence = get_top_predictions(
        probabilities,
        top_k=1
    )[0]

    predicted_label = CLASS_NAMES[predicted_index]

    return predicted_label, float(confidence)


# ==================== Interactive Prediction ====================

def interactive_prediction(model: tf.keras.Model) -> None:
    """Build text from a sequence of ASL images."""

    sequence = ""

    print("\nASL Recognition System")
    print("Enter an image path or type 'exit'.")

    while True:

        image_path = input(
            "\nImage path: "
        ).strip().strip('"')

        if image_path.lower() == "exit":
            break

        if not image_path:
            print("Please enter a valid image path.")
            continue

        try:

            label, confidence = predict_image(
                model,
                image_path
            )

            if label == "space":
                sequence += " "

            elif label == "del":
                sequence = sequence[:-1]

            elif label != "nothing":
                sequence += label

            print(f"Prediction: {label}")
            print(f"Confidence: {confidence:.2%}")
            print(f"Current text: {sequence}")

        except (ValueError, OSError) as error:

            print(f"Error: {error}")

    print(f"\nFinal text: {sequence}")


# ==================== Main Pipeline ====================

def main() -> None:
    """Run the ASL image prediction pipeline."""

    parser = argparse.ArgumentParser(
        description="Predict ASL signs from images."
    )

    parser.add_argument(
        "--model",
        type=str.lower,
        choices=[
            name.lower() for name in MODEL_NAMES
        ],
        default="cnn",
        help="Select a trained model."
    )

    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to the input image."
    )

    args = parser.parse_args()

    model = load_trained_model(args.model)

    if args.image:

        label, confidence = predict_image(
            model,
            args.image
        )

        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2%}")

    else:

        interactive_prediction(model)


if __name__ == "__main__":
    main()
