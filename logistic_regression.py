from numbers import Real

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


def train_binary_logistic_regression(
    X,
    y_true,
    learning_rate=0.1,
    iterations=1000,
):
    features = np.asarray(X, dtype=float)
    labels = np.asarray(y_true, dtype=float)

    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Features matrix cannot be empty")
    if labels.ndim != 1:
        raise ValueError("Labels must be one-dimensional")
    if features.shape[0] != labels.size:
        raise ValueError("Features and labels must have the same row count")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(labels)):
        raise ValueError("Features and labels must contain only finite values")
    if np.any((labels != 0.0) & (labels != 1.0)):
        raise ValueError("Binary labels must be either 0 or 1")
    if (
        not isinstance(learning_rate, Real)
        or isinstance(learning_rate, bool)
        or not np.isfinite(learning_rate)
    ):
        raise ValueError("Learning rate must be a finite number")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be greater than zero")
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool):
        raise ValueError("Iterations must be an integer")
    if iterations <= 0:
        raise ValueError("Iterations must be greater than zero")

    weights = np.zeros(features.shape[1], dtype=float)
    bias = 0.0
    loss_history = []

    for _ in range(iterations):
        linear_scores = features @ weights + bias
        probabilities = sigmoid(linear_scores)
        loss = binary_cross_entropy(labels, probabilities)
        weights_gradient, bias_gradient = compute_gradient(
            features,
            labels,
            probabilities,
        )

        weights -= learning_rate * weights_gradient
        bias -= learning_rate * bias_gradient
        loss_history.append(loss)

        if not np.all(np.isfinite(weights)) or not np.isfinite(bias):
            raise ValueError("Training diverged; try a smaller learning rate")

    return weights, bias, loss_history


def train_one_vs_all(X, y_true, learning_rate=0.1, iterations=1000):
    features = np.asarray(X, dtype=float)
    labels = np.asarray(y_true, dtype=object)

    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Features matrix cannot be empty")
    if labels.ndim != 1:
        raise ValueError("Class labels must be one-dimensional")
    if labels.size == 0:
        raise ValueError("Class labels cannot be empty")
    if features.shape[0] != labels.size:
        raise ValueError("Features and class labels must have the same row count")
    if not np.all(np.isfinite(features)):
        raise ValueError("Features must contain only finite values")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Every class label must be a non-empty string")

    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise ValueError("One-vs-all training requires at least two classes")

    models = {}
    loss_histories = {}

    for class_name in classes:
        binary_labels = (labels == class_name).astype(float)
        weights, bias, losses = train_binary_logistic_regression(
            features,
            binary_labels,
            learning_rate=learning_rate,
            iterations=iterations,
        )
        models[class_name] = {
            "weights": weights,
            "bias": bias,
        }
        loss_histories[class_name] = losses

    return models, loss_histories


def predict_one_vs_all(X, models):
    features = np.asarray(X, dtype=float)

    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Features matrix cannot be empty")
    if not np.all(np.isfinite(features)):
        raise ValueError("Features must contain only finite values")
    if not isinstance(models, dict) or not models:
        raise ValueError("Models must be a non-empty dictionary")

    classes = []
    probabilities_by_class = []

    for class_name, model in models.items():
        if not isinstance(class_name, str) or not class_name:
            raise ValueError("Every model must have a non-empty class name")
        if not isinstance(model, dict) or "weights" not in model or "bias" not in model:
            raise ValueError(f"Invalid model for class: {class_name}")

        weights = np.asarray(model["weights"], dtype=float)
        bias = model["bias"]
        if weights.shape != (features.shape[1],):
            raise ValueError(f"Invalid weights shape for class: {class_name}")
        if not np.all(np.isfinite(weights)) or not isinstance(bias, Real):
            raise ValueError(f"Invalid parameters for class: {class_name}")
        if isinstance(bias, bool) or not np.isfinite(bias):
            raise ValueError(f"Invalid parameters for class: {class_name}")

        classes.append(class_name)
        probabilities_by_class.append(sigmoid(features @ weights + bias))

    probability_matrix = np.column_stack(probabilities_by_class)
    predicted_indices = np.argmax(probability_matrix, axis=1)
    predicted_classes = np.asarray(classes, dtype=object)[predicted_indices]
    return predicted_classes, probability_matrix
