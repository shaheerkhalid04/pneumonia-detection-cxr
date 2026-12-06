"""Model 3: DenseNet121 pretrained on ImageNet, fine-tuned in two phases.

The freeze / train head / unfreeze at a low learning rate recipe, including
calling the base with training=False so BatchNorm stays in inference mode, is
adapted from the Keras guide "Transfer learning & fine-tuning":
https://keras.io/guides/transfer_learning/
Reference for the network: Huang et al., "Densely Connected Convolutional
Networks", CVPR 2017.
"""
import tensorflow as tf
from tensorflow.keras import layers

from src.config import DENSENET_SIZE, SEED

HEAD_LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
TOP_BLOCKS = ("conv5_",)  # layer-name prefixes unfrozen in phase 2


def _compile(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="binary_crossentropy")


def build(weights="imagenet", dropout: float = 0.0, l2: float = 0.0):
    """Frozen DenseNet121, global average pooling and a sigmoid head.

    Input: images already passed through densenet.preprocess_input.
    Returns (model, base); the model is compiled for phase 1.
    """
    base = tf.keras.applications.DenseNet121(
        include_top=False, weights=weights, input_shape=(*DENSENET_SIZE, 3))
    base.trainable = False
    inputs = tf.keras.Input((*DENSENET_SIZE, 3))
    x = base(inputs, training=False)  # BatchNorm uses its ImageNet statistics, always
    x = layers.GlobalAveragePooling2D()(x)
    if dropout:
        x = layers.Dropout(dropout, seed=SEED)(x)
    regularizer = tf.keras.regularizers.L2(l2) if l2 else None
    outputs = layers.Dense(1, activation="sigmoid", kernel_regularizer=regularizer)(x)
    model = tf.keras.Model(inputs, outputs, name="densenet121_transfer")
    _compile(model, HEAD_LEARNING_RATE)
    return model, base


def unfreeze_top(model, base, prefixes=TOP_BLOCKS):
    """Phase 2: train the chosen top blocks at a low rate; BatchNorm stays frozen."""
    base.trainable = True
    for layer in base.layers:
        layer.trainable = (layer.name.startswith(tuple(prefixes))
                           and not isinstance(layer, layers.BatchNormalization))
    _compile(model, FINE_TUNE_LEARNING_RATE)
