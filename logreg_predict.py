import argparse
import json
from pathlib import Path

import pandas as pd

from logistic_regression import predict_one_vs_all
from preprocessing import load_dataset, transform_features


def load_model(model_path):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        model_data = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError("Model file is not valid JSON") from error

    required_keys = {"features", "classes", "preprocessing", "models"}
    if not isinstance(model_data, dict) or not required_keys.issubset(model_data):
        raise ValueError("Model file is missing required fields")
    if not isinstance(model_data["features"], list) or not model_data["features"]:
        raise ValueError("Model contains no features")
    if model_data["classes"] != list(model_data["models"].keys()):
        raise ValueError("Model classes and stored classifiers do not match")

    preprocessing = model_data["preprocessing"]
    if not isinstance(preprocessing, dict):
        raise ValueError("Invalid preprocessing parameters")
    if "means" not in preprocessing or "standard_deviations" not in preprocessing:
        raise ValueError("Model is missing preprocessing parameters")

    return model_data


def main():
    parser = argparse.ArgumentParser(
        description="Predict Hogwarts houses with trained logistic-regression models."
    )
    parser.add_argument("dataset", help="Path to dataset_test.csv")
    parser.add_argument("weights", help="Path to the trained JSON model")
    parser.add_argument(
        "--output",
        default="houses.csv",
        help="Prediction file path (default: houses.csv)",
    )
    arguments = parser.parse_args()

    try:
        model_data = load_model(arguments.weights)
        X, _ = load_dataset(
            arguments.dataset,
            model_data["features"],
            require_labels=False,
        )
        preprocessing = model_data["preprocessing"]
        transformed = transform_features(
            X,
            preprocessing["means"],
            preprocessing["standard_deviations"],
        )
        predictions, _ = predict_one_vs_all(transformed, model_data["models"])
        output = pd.DataFrame(
            {
                "Index": range(len(predictions)),
                "Hogwarts House": predictions,
            }
        )
        output.to_csv(arguments.output, index=False)
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    print(f"Generated {len(predictions)} predictions")
    print(f"Predictions saved to: {arguments.output}")


if __name__ == "__main__":
    main()
