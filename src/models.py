
"""Deep learning architectures for ASL recognition."""

from tensorflow.keras import Sequential, Input

from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Activation,
    Dense,
    Flatten,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D,
)

from tensorflow.keras.applications import (
    VGG16,
    VGG19,
    ResNet50,
    MobileNet,
)

from tensorflow.keras.optimizers import Adam

from .config import (
    INPUT_SHAPE,
    NUM_CLASSES,
    LEARNING_RATE,
)


# ==================== Custom CNN ====================

def build_cnn():
    """Build the custom CNN architecture."""

    model = Sequential([
        Input(shape=INPUT_SHAPE),

        Conv2D(32, (3, 3)),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3)),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3)),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(128, activation="relu"),
        Dropout(0.5),

        Dense(NUM_CLASSES, activation="softmax")

    ], name="ASL_CNN")

    return model


# ==================== VGG16 ====================

def build_vgg16():
    """Build a VGG16 transfer learning model."""

    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE
    )

    base_model.trainable = False

    model = Sequential([
        base_model,
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")

    ], name="ASL_VGG16")

    return model


# ==================== VGG19 ====================

def build_vgg19():
    """Build a VGG19 transfer learning model."""

    base_model = VGG19(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE
    )

    base_model.trainable = False

    model = Sequential([
        base_model,
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")

    ], name="ASL_VGG19")

    return model


# ==================== ResNet50 ====================

def build_resnet50():
    """Build a ResNet50 transfer learning model."""

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE
    )

    base_model.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")

    ], name="ASL_ResNet50")

    return model


# ==================== MobileNet ====================

def build_mobilenet():
    """Build a MobileNet transfer learning model."""

    base_model = MobileNet(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE
    )

    base_model.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax")

    ], name="ASL_MobileNet")

    return model


# ==================== Model Compilation ====================

def compile_model(model):
    """Compile a model for multiclass classification."""

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==================== Model Factory ====================

def get_model(model_name):
    """Create and compile a selected model."""

    builders = {
        "cnn": build_cnn,
        "vgg16": build_vgg16,
        "vgg19": build_vgg19,
        "resnet50": build_resnet50,
        "mobilenet": build_mobilenet,
    }

    model_name = model_name.strip().lower()

    if model_name not in builders:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {list(builders)}"
        )

    model = builders[model_name]()

    return compile_model(model)
