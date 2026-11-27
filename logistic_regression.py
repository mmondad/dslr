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
