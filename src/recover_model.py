"""Rebuild the original MobileNet topology and restore every saved weight."""
import argparse
from pathlib import Path
import tensorflow as tf
from .config import INPUT_SHAPE, NUM_CLASSES, MODELS_DIR

def recover(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    backbone = tf.keras.applications.MobileNet(
        input_shape=INPUT_SHAPE, include_top=False, weights=None)
    backbone.trainable = False
    model = tf.keras.Sequential([
        tf.keras.Input(shape=INPUT_SHAPE), backbone,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.load_weights(str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination))
    print(f"Recovered weights saved: {destination}")
    return model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "mobilenet.keras")
    args = parser.parse_args()
    recover(args.source, args.output).summary()

if __name__ == "__main__":
    main()
