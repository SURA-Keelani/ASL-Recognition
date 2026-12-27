"""Inference with the original training-time BGR image contract."""
from pathlib import Path
import numpy as np
import cv2
from skimage.transform import resize
from .config import INPUT_SHAPE, NUM_CLASSES, CLASS_NAMES, MODELS_DIR

def load_classifier(path=MODELS_DIR / "mobilenet.keras"):
    import tensorflow as tf
    model = tf.keras.models.load_model(str(path), compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != INPUT_SHAPE or model.output_shape[-1] != NUM_CLASSES:
        raise ValueError("Expected a 64×64 RGB-shaped (BGR channel order), 29-class model.")
    return model

def preprocess_bgr(image):
    if image is None or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected a decoded three-channel image.")
    return resize(image, INPUT_SHAPE, anti_aliasing=True).astype(np.float32)

def read_image(path):
    return preprocess_bgr(cv2.imread(str(path), cv2.IMREAD_COLOR))

def decode_image(data):
    return preprocess_bgr(cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR))

def classify(model, image, threshold=0.85):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1].")
    scores = np.asarray(model.predict(image[None, ...], verbose=0))[0]
    if (scores.shape != (NUM_CLASSES,) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)
            or not np.isclose(scores.sum(), 1.0, atol=1e-3)):
        raise ValueError("Unexpected model output.")
    top = np.argsort(-scores, kind="stable")[:3]
    return {"accepted": bool(scores[top[0]] >= threshold),
            "top3": [{"label": CLASS_NAMES[i], "score": float(scores[i])} for i in top]}

def apply_label(text, label):
    if label == "space":
        return text + " "
    if label == "del":
        return text[:-1]
    if label == "nothing":
        return text
    if label in CLASS_NAMES:
        return text + label
    raise ValueError("Unknown ASL class.")
