"""Shared Keras model architecture builders for BatikVision (portable across TF/Keras versions)."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_custom_cnn_architecture(num_classes: int = 5) -> keras.Model:
    """
    Model A: Custom CNN
    Input (224x224x3) -> [Conv2D + BatchNorm + ReLU + MaxPool] x 4 -> GAP -> Dropout -> Dense -> Softmax
    """
    inputs = keras.Input(shape=(224, 224, 3), name="input_image")

    # Block 1 (224 -> 56)
    x = layers.Conv2D(32, (5, 5), strides=2, padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Block 2 (56 -> 28)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Block 3 (28 -> 14)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    # Block 4 (14 -> 7)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.45, name="dropout1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dense1")(x)
    x = layers.Dropout(0.30, name="dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="BatikVision_Custom_CNN")


def build_resnet50_architecture(
    num_classes: int = 5, weights: str | None = None
) -> keras.Model:
    """
    Model B: Transfer Learning ResNet50
    Input (224x224x3) -> ResNet50 Backbone (GAP) -> BatchNorm/Dropout -> Dense(256) -> Softmax
    """
    backbone = keras.applications.ResNet50(
        weights=weights,
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(224, 224, 3), name="input_image")
    x = backbone(inputs, training=False)
    x = layers.BatchNormalization(name="head_bn1")(x)
    x = layers.Dropout(0.45, name="head_dropout1")(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(2e-4),
        name="head_dense",
    )(x)
    x = layers.BatchNormalization(name="head_bn2")(x)
    x = layers.Dropout(0.30, name="head_dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="head_predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="BatikVision_ResNet50_Transfer")
