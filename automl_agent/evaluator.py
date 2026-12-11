
"""
Model Evaluator Module
----------------------

Evaluates classification and regression models
using actual predictions from held-out test data.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def evaluate_classification(y_test, predictions):
    """
    Evaluate classification model.
    """

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision_weighted": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        )
    }


def evaluate_regression(y_test, predictions):
    """
    Evaluate regression model.
    """

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    return {
        "rmse": float(rmse),

        "mae": float(
            mean_absolute_error(
                y_test,
                predictions
            )
        ),

        "r2": float(
            r2_score(
                y_test,
                predictions
            )
        )
    }


def evaluate_model(
    y_test,
    predictions,
    task_type
):
    """
    Select the appropriate evaluation method.
    """

    if task_type == "classification":

        metrics = evaluate_classification(
            y_test,
            predictions
        )

    elif task_type == "regression":

        metrics = evaluate_regression(
            y_test,
            predictions
        )

    else:

        raise ValueError(
            "Unsupported task type."
        )

    return metrics


def calculate_selection_score(
    metrics,
    task_type,
    preferred_metric="auto"
):
    """
    Calculate a comparable selection score.

    Higher scores are always better.
    """

    if task_type == "classification":

        allowed_metrics = [
            "accuracy",
            "f1_weighted"
        ]

        default_metric = "f1_weighted"

    else:

        allowed_metrics = [
            "rmse",
            "mae",
            "r2"
        ]

        default_metric = "rmse"

    metric = preferred_metric.lower()

    if metric == "auto" or metric not in allowed_metrics:
        metric = default_metric

    value = metrics[metric]

    if metric in ["rmse", "mae"]:
        score = -value
    else:
        score = value

    return {
        "selection_metric": metric,
        "selection_score": float(score),
        "metric_value": float(value)
    }
