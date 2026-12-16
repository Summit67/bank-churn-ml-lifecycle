"""Portable inference for the fitted sklearn pipeline."""
import math


def predict(model, row):
    if model["name"] == "baseline":
        return model["constant"]
    terms = [model["bias"]]
    for col, weights in model["categories"].items():
        terms.append(weights.get(str(row[col]), 0.0))
    for col, (mean, scale, weight) in model["numbers"].items():
        terms.append((row[col] - mean) / scale * weight)
    return int(math.fsum(terms) > 0)


def f1(expected, actual):
    tp = sum(y * p for y, p in zip(expected, actual, strict=True))
    return 2 * tp / (sum(expected) + sum(actual) or 1)
