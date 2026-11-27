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
