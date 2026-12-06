"""Model 2: a small convolutional network trained from scratch."""
import tensorflow as tf
from tensorflow.keras import layers

from src.config import CNN_SIZE, SEED

LEARNING_RATE = 1e-3
BASE_FILTERS = (32, 64, 128, 128)


def build(filters=BASE_FILTERS, dropout: float = 0.0, l2: float = 0.0) -> tf.keras.Model:
    """Conv + ReLU + max-pool blocks, global average pooling, sigmoid output.

    Input: grayscale images in [0, 1]. The baseline has no dropout and no L2;
    they are switched on only if the diagnosis shows high variance.
    """
    regularizer = tf.keras.regularizers.L2(l2) if l2 else None
    inputs = tf.keras.Input((*CNN_SIZE, 1))
    x = inputs
    for count in filters:
        x = layers.Conv2D(count, 3, padding="same", activation="relu",
                          kernel_regularizer=regularizer)(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizer)(x)
    if dropout:
        x = layers.Dropout(dropout, seed=SEED)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="small_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="binary_crossentropy")
    return model


def xray_augmentation(seed: int = SEED) -> tf.keras.Model:
    """Mild changes that a real chest film could show. Works on 0-255 images.

    No flips: a vertical flip is impossible, and a horizontal one would move the
    heart to the wrong side. Empty corners are filled black, like a film border.
    """
    fill = {"fill_mode": "constant", "fill_value": 0.0}
    return tf.keras.Sequential([
        layers.RandomRotation(10 / 360, seed=seed, **fill),
        layers.RandomTranslation(0.05, 0.05, seed=seed + 1, **fill),
        layers.RandomZoom(0.1, seed=seed + 2, **fill),
        layers.RandomContrast(0.1, seed=seed + 3),
    ], name="xray_augmentation")
