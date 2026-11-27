from pathlib import Path

import numpy as np
import pandas as pd


HOUSE_COLUMN = "Hogwarts House"


def load_feature_names(features_path): # Done
    path = Path(features_path)
    if not path.is_file():
        raise FileNotFoundError(f"Features file not found: {path}")

    features = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not features:
        raise ValueError("The features file is empty")
    if len(features) != len(set(features)):
        raise ValueError("The features file contains duplicate names")
    return features


def load_dataset(dataset_path, features, require_labels=True): # Done
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)
    missing_columns = [feature for feature in features if feature not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns: {', '.join(missing_columns)}")

    if require_labels and HOUSE_COLUMN not in dataframe.columns:
        raise ValueError(f"Missing label column: {HOUSE_COLUMN}")

    try:
        X = dataframe[features].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("All selected features must contain numeric values") from error

    y = dataframe[HOUSE_COLUMN].to_numpy() if require_labels else None
    return X, y


def fit_preprocessor(X): # Done
    X = _validate_matrix(X)
    means = np.empty(X.shape[1], dtype=float)
    standard_deviations = np.empty(X.shape[1], dtype=float)

    for column_index in range(X.shape[1]):
        valid_values = [
            value for value in X[:, column_index] if not np.isnan(value)
        ]
        if not valid_values:
            raise ValueError(f"Feature at index {column_index} contains only NaN values")

        mean = sum(valid_values) / len(valid_values)
        variance = sum((value - mean) ** 2 for value in valid_values) / X.shape[0]
        standard_deviation = variance ** 0.5

        means[column_index] = mean
        standard_deviations[column_index] = (
            standard_deviation if standard_deviation != 0 else 1.0
        )

    return means, standard_deviations


def transform_features(X, means, standard_deviations): # Done
    X = _validate_matrix(X).copy()
    means = np.asarray(means, dtype=float)
    standard_deviations = np.asarray(standard_deviations, dtype=float)

    expected_shape = (X.shape[1],)
    if means.shape != expected_shape or standard_deviations.shape != expected_shape:
        raise ValueError("Preprocessing parameters do not match the feature count")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(standard_deviations)):
        raise ValueError("Preprocessing parameters must be finite")
    if np.any(standard_deviations <= 0):
        raise ValueError("Standard deviations must be greater than zero")

    missing_rows, missing_columns = np.where(np.isnan(X))
    X[missing_rows, missing_columns] = means[missing_columns]
    X = (X - means) / standard_deviations

    if not np.all(np.isfinite(X)):
        raise ValueError("The transformed data contains non-finite values")
    return X


def fit_transform_features(X): # Done
    means, standard_deviations = fit_preprocessor(X)
    transformed = transform_features(X, means, standard_deviations)
    return transformed, means, standard_deviations


def _validate_matrix(X): # Done
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Features matrix cannot be empty")
    if np.any(np.isinf(X)):
        raise ValueError("Features cannot contain infinite values")
    return X
