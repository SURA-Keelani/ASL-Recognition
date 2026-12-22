
"""Model evaluation and performance visualization."""

import argparse

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf

from keras.models import load_model

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from .config import (
    MODELS_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    MODEL_NAMES,
)

from .utils import (
    save_json,
    create_directories,
)

from .data_loader import prepare_dataset


# ==================== Training Curves ====================

def plot_training_history(model_name):
    """Generate training accuracy and loss curves."""

    history_path = (
        RESULTS_DIR / f"{model_name}_history.csv"
    )

    if not history_path.exists():
        print("Training history not found.")
        return

    history = pd.read_csv(history_path)

    epochs = np.arange(1, len(history) + 1)

    # Accuracy Curve

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(f"{model_name.upper()} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{model_name}_accuracy.png",
        dpi=200
    )

    plt.close()

    # Loss Curve

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.title(f"{model_name.upper()} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{model_name}_loss.png",
        dpi=200
    )

    plt.close()


# ==================== Confusion Matrix ====================

def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name
):
    """Generate and save a confusion matrix."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES)
    )

    plt.figure(figsize=(16, 14))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title(
        f"{model_name.upper()} - Confusion Matrix"
    )

    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        f"{model_name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()


# ==================== Model Evaluation ====================

def evaluate_model(model_name, dataset):
    """Evaluate a trained model using the test pipeline."""

    model_name = model_name.lower()

    tf.keras.backend.clear_session()

    model_path = MODELS_DIR / f"{model_name}.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"\nEvaluating model: {model_name.upper()}")

    model = load_model(str(model_path))

    test_ds = dataset["test_ds"]
    y_test = dataset["y_test"]

    # Evaluate accuracy and loss

    evaluation = model.evaluate(
        test_ds,
        verbose=1,
        return_dict=True
    )

    loss = evaluation["loss"]
    accuracy = evaluation["accuracy"]

    # Generate predictions

    probabilities = model.predict(
        test_ds,
        verbose=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    if len(predictions) != len(y_test):
        raise ValueError(
            "Predictions and test labels do not match."
        )

    # Classification report

    report = classification_report(
        y_test,
        predictions,
        labels=range(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        RESULTS_DIR /
        f"{model_name}_classification_report.csv"
    )

    # Save evaluation metrics

    metrics = {
        "model": model_name,
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
        "precision": float(
            report["weighted avg"]["precision"]
        ),
        "recall": float(
            report["weighted avg"]["recall"]
        ),
        "f1_score": float(
            report["weighted avg"]["f1-score"]
        )
    }

    save_json(
        metrics,
        RESULTS_DIR / f"{model_name}_metrics.json"
    )

    # Generate visualizations

    plot_confusion_matrix(
        y_test,
        predictions,
        model_name
    )

    plot_training_history(model_name)

    print(f"\nModel: {model_name.upper()}")
    print(f"Test Accuracy: {accuracy:.4%}")
    print(f"Test Loss: {loss:.4f}")

    del model

    tf.keras.backend.clear_session()

    return metrics


# ==================== Main Pipeline ====================

def main():
    """Run the model evaluation pipeline."""

    parser = argparse.ArgumentParser(
        description="Evaluate ASL recognition models."
    )

    parser.add_argument(
        "--model",
        type=str.lower,
        choices=[
            name.lower() for name in MODEL_NAMES
        ] + ["all"],
        default="cnn",
        help="Select a model to evaluate."
    )

    args = parser.parse_args()

    create_directories()

    dataset = prepare_dataset()

    if args.model == "all":

        results = []

        for model_name in MODEL_NAMES:

            metrics = evaluate_model(
                model_name,
                dataset
            )

            results.append(metrics)

        comparison = pd.DataFrame(results)

        comparison.to_csv(
            RESULTS_DIR / "model_comparison.csv",
            index=False
        )

        print("\nModel Comparison:")
        print(comparison.to_string(index=False))

    else:

        evaluate_model(args.model, dataset)


if __name__ == "__main__":
    main()
