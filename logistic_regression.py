import numpy as np


def sigmoid(z):
    values = np.asarray(z, dtype=float)
    probabilities = np.empty_like(values)

    positive = values >= 0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-values[positive]))

    negative = ~positive
    exponentials = np.exp(values[negative])
    probabilities[negative] = exponentials / (1.0 + exponentials)

    if probabilities.ndim == 0:
        return float(probabilities)
    return probabilities


def binary_cross_entropy(y_true, probabilities):
    labels = np.asarray(y_true, dtype=float)
    predictions = np.asarray(probabilities, dtype=float)

    if labels.shape != predictions.shape:
        raise ValueError("Labels and probabilities must have the same shape")
    if labels.size == 0:
        raise ValueError("Labels and probabilities cannot be empty")
    if not np.all(np.isfinite(labels)) or not np.all(np.isfinite(predictions)):
        raise ValueError("Labels and probabilities must contain only finite values")
    if np.any((labels != 0.0) & (labels != 1.0)):
        raise ValueError("Binary labels must be either 0 or 1")
    if np.any((predictions < 0.0) | (predictions > 1.0)):
        raise ValueError("Probabilities must be between 0 and 1")

    epsilon = np.finfo(float).eps
    safe_predictions = np.clip(predictions, epsilon, 1.0 - epsilon)
    losses = -(
        labels * np.log(safe_predictions)
        + (1.0 - labels) * np.log(1.0 - safe_predictions)
    )
    return float(np.sum(losses) / losses.size)


def compute_gradient(X, y_true, probabilities):
    features = np.asarray(X, dtype=float)
    labels = np.asarray(y_true, dtype=float)
    predictions = np.asarray(probabilities, dtype=float)

    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Features matrix cannot be empty")
    if labels.ndim != 1 or predictions.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional")
    if labels.shape != predictions.shape:
        raise ValueError("Labels and probabilities must have the same shape")
    if features.shape[0] != labels.size:
        raise ValueError("Features, labels, and probabilities must have the same row count")
    if not np.all(np.isfinite(features)):
        raise ValueError("Features must contain only finite values")
    if not np.all(np.isfinite(labels)) or not np.all(np.isfinite(predictions)):
        raise ValueError("Labels and probabilities must contain only finite values")
    if np.any((labels != 0.0) & (labels != 1.0)):
        raise ValueError("Binary labels must be either 0 or 1")
    if np.any((predictions < 0.0) | (predictions > 1.0)):
        raise ValueError("Probabilities must be between 0 and 1")

    errors = predictions - labels
    examples_count = features.shape[0]
    weights_gradient = (features.T @ errors) / examples_count
    bias_gradient = np.sum(errors) / examples_count
    return weights_gradient, float(bias_gradient)
