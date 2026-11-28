import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logistic_regression import predict_one_vs_all, train_one_vs_all
from preprocessing import (
    fit_transform_features,
    load_dataset,
    load_feature_names,
    transform_features,
)


DEFAULT_FEATURES_PATH = Path(__file__).resolve().parent / "dslr_kh/matiere-model.txt"


def cross_validate(X, labels, folds, learning_rate, iterations, seed=42):
    if folds < 2:
        raise ValueError("Validation folds must be at least 2")

    labels = np.asarray(labels, dtype=object)
    random_generator = np.random.default_rng(seed)
    fold_indices = [[] for _ in range(folds)]

    for class_name in sorted(set(labels.tolist())):
        class_indices = np.where(labels == class_name)[0]
        if class_indices.size < folds:
            raise ValueError("Validation folds exceed the smallest class size")
        random_generator.shuffle(class_indices)
        for fold_index, indices in enumerate(np.array_split(class_indices, folds)):
            fold_indices[fold_index].extend(indices.tolist())

    accuracies = []
    for validation_fold in range(folds):
        validation_indices = np.asarray(fold_indices[validation_fold], dtype=int)
        training_indices = np.asarray(
            [
                index
                for fold_index, indices in enumerate(fold_indices)
                if fold_index != validation_fold
                for index in indices
            ],
            dtype=int,
        )

        training_X, means, standard_deviations = fit_transform_features(
            X[training_indices]
        )
        validation_X = transform_features(
            X[validation_indices], means, standard_deviations
        )
        models, _ = train_one_vs_all(
            training_X,
            labels[training_indices],
            learning_rate=learning_rate,
            iterations=iterations,
        )
        predictions, _ = predict_one_vs_all(validation_X, models)
        accuracies.append(float(np.mean(predictions == labels[validation_indices])))

    return accuracies


def save_model(
    output_path,
    feature_names,
    means,
    standard_deviations,
    models,
    learning_rate,
    iterations,
    loss_histories,
):
    serializable_models = {}
    for class_name, model in models.items():
        serializable_models[class_name] = {
            "weights": model["weights"].tolist(),
            "bias": float(model["bias"]),
        }

    model_data = {
        "features": feature_names,
        "classes": list(models.keys()),
        "preprocessing": {
            "means": means.tolist(),
            "standard_deviations": standard_deviations.tolist(),
        },
        "models": serializable_models,
        "training": {
            "learning_rate": learning_rate,
            "iterations": iterations,
            "final_losses": {
                class_name: float(losses[-1])
                for class_name, losses in loss_histories.items()
            },
        },
    }

    path = Path(output_path)
    path.write_text(json.dumps(model_data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train a one-vs-all logistic-regression model for Hogwarts houses."
    )
    parser.add_argument("dataset", help="Path to dataset_train.csv")
    parser.add_argument(
        "--features",
        default=str(DEFAULT_FEATURES_PATH),
        help="Path to the selected-features text file",
    )
    parser.add_argument(
        "--output",
        default="weights.json",
        help="Path of the generated model file (default: weights.json)",
    )
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument(
        "--validation-folds",
        type=int,
        default=0,
        help="Run stratified cross-validation before final training",
    )
    arguments = parser.parse_args()

    try:
        feature_names = load_feature_names(arguments.features)
        X, labels = load_dataset(arguments.dataset, feature_names)
        validation_accuracies = []
        if arguments.validation_folds:
            validation_accuracies = cross_validate(
                X,
                labels,
                arguments.validation_folds,
                arguments.learning_rate,
                arguments.iterations,
            )
        transformed, means, standard_deviations = fit_transform_features(X)
        models, loss_histories = train_one_vs_all(
            transformed,
            labels,
            learning_rate=arguments.learning_rate,
            iterations=arguments.iterations,
        )
        predictions, _ = predict_one_vs_all(transformed, models)
        training_accuracy = np.mean(predictions == labels)
        save_model(
            arguments.output,
            feature_names,
            means,
            standard_deviations,
            models,
            arguments.learning_rate,
            arguments.iterations,
            loss_histories,
        )
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    if validation_accuracies:
        for fold_index, accuracy in enumerate(validation_accuracies, start=1):
            print(f"Validation fold {fold_index}: {accuracy * 100:.2f}%")
        print(f"Mean validation accuracy: {np.mean(validation_accuracies) * 100:.2f}%")
    print(f"Trained {len(models)} one-vs-all models")
    for class_name, losses in loss_histories.items():
        print(
            f"{class_name:<12} "
            f"loss: {losses[0]:.6f} -> {losses[-1]:.6f}"
        )
    print(f"Training accuracy: {training_accuracy * 100:.2f}%")
    print(f"Model saved to: {arguments.output}")


if __name__ == "__main__":
    main()
