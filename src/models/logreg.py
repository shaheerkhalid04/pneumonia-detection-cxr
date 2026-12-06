"""Model 1: logistic regression on 64x64 pixels with L2 regularization."""
import tensorflow as tf

LEARNING_RATE = 1e-4


def build(train_features, l2: float) -> tf.keras.Model:
    """One sigmoid unit on standardized pixels, compiled with Adam.

    train_features: (n, 4096) array in [0, 1]. Its per-pixel mean and variance
    are stored in the model, so CV and test are scaled with training statistics.
    The loss adds l2 * sum(w^2); the bias is not penalized.
    """
    model = tf.keras.Sequential([
        tf.keras.Input((train_features.shape[1],)),
        tf.keras.layers.Normalization(mean=train_features.mean(axis=0),
                                      variance=train_features.var(axis=0)),
        tf.keras.layers.Dense(1, activation="sigmoid",
                              kernel_regularizer=tf.keras.regularizers.L2(l2)),
    ], name="logreg")
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="binary_crossentropy")
    return model
