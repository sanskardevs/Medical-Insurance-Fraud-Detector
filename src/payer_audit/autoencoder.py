"""Compact Keras autoencoder for provider-level anomaly review signals."""

from __future__ import annotations

from typing import Any

import numpy as np

from payer_audit.deep_classifier import evaluate_binary_scores, select_review_threshold


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError("Install payer-audit[unit5-neural] to use the Keras autoencoder.") from exc
    return tf


def build_autoencoder(input_dim: int, *, seed: int = 31415):
    """Build the requested 64/32/8/32/64 dense reconstruction network."""
    if input_dim < 1:
        raise ValueError("input_dim must be positive.")
    tf = _tensorflow()
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(input_dim,), name="provider_features")
    encoded = tf.keras.layers.Dense(64, activation="relu", name="encoder_64")(inputs)
    encoded = tf.keras.layers.Dense(32, activation="relu", name="encoder_32")(encoded)
    latent = tf.keras.layers.Dense(8, name="latent_8")(encoded)
    decoded = tf.keras.layers.Dense(32, activation="relu", name="decoder_32")(latent)
    decoded = tf.keras.layers.Dense(64, activation="relu", name="decoder_64")(decoded)
    outputs = tf.keras.layers.Dense(input_dim, activation="linear", name="reconstruction")(decoded)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="payer_audit_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mean_squared_error")
    return model


def reconstruction_error(model: Any, values: Any, *, batch_size: int = 512) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    reconstructed = model.predict(matrix, batch_size=batch_size, verbose=0)
    return np.mean(np.square(matrix - reconstructed), axis=1, dtype=np.float64)


def fit_autoencoder(
    train_normal: Any,
    validation_normal: Any,
    *,
    seed: int = 31415,
    max_epochs: int = 25,
    patience: int = 4,
    batch_size: int = 64,
) -> tuple[Any, list[dict[str, float]]]:
    """Train on negative-label training providers and stop on negative validation rows."""
    tf = _tensorflow()
    tf.keras.utils.set_random_seed(seed)
    train_x = np.asarray(train_normal, dtype=np.float32)
    valid_x = np.asarray(validation_normal, dtype=np.float32)
    if train_x.ndim != 2 or valid_x.ndim != 2 or train_x.shape[1] != valid_x.shape[1]:
        raise ValueError("Autoencoder train and validation arrays must be compatible matrices.")
    if len(train_x) == 0 or len(valid_x) == 0:
        raise ValueError("Autoencoder needs negative training and validation providers.")
    model = build_autoencoder(train_x.shape[1], seed=seed)
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, min_delta=1e-5
    )
    fit = model.fit(
        train_x,
        train_x,
        validation_data=(valid_x, valid_x),
        epochs=max_epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[callback],
        verbose=0,
    )
    history = [
        {"epoch": float(index + 1), "loss": float(loss), "validation_loss": float(fit.history["val_loss"][index])}
        for index, loss in enumerate(fit.history["loss"])
    ]
    return model, history


def choose_and_evaluate_threshold(validation_labels: Any, validation_errors: Any, test_labels: Any, test_errors: Any):
    """Choose the validation-only threshold and evaluate the held-out test scores."""
    threshold = select_review_threshold(validation_labels, validation_errors)
    metrics = evaluate_binary_scores(test_labels, test_errors, threshold)
    metrics["score_semantics"] = "un-calibrated mean squared reconstruction error; larger means less like the training proxy-normal cohort"
    metrics["threshold_selection"] = "maximum validation F1; ties favor the larger threshold"
    return threshold, metrics
