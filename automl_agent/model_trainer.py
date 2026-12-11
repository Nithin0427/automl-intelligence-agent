
"""
Model Trainer Module
--------------------

Trains candidate machine learning models
for classification and regression.
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LogisticRegression,
    Ridge
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from automl_agent.preprocessing import build_preprocessor


CLASSIFICATION_MODELS = [
    "logistic_regression",
    "random_forest",
    "decision_tree"
]

REGRESSION_MODELS = [
    "ridge",
    "random_forest",
    "decision_tree"
]


def split_dataset(X, y, task_type):
    """
    Split dataset into training and testing data.
    """

    stratify = None

    if task_type == "classification":
        counts = y.value_counts()

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

        if counts.min() >= 2:
            stratify = y

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify
    )


def get_model(model_name, task_type):
    """
    Return an ML model based on task and model name.
    """

    if task_type == "classification":

        models = {
            "logistic_regression":
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                ),

            "random_forest":
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=14,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                ),

            "decision_tree":
                DecisionTreeClassifier(
                    max_depth=10,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42
                )
        }

    elif task_type == "regression":

        models = {
            "ridge":
                Ridge(alpha=1.0),

            "random_forest":
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=14,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                ),

            "decision_tree":
                DecisionTreeRegressor(
                    max_depth=10,
                    min_samples_leaf=2,
                    random_state=42
                )
        }

    else:
        raise ValueError(
            "Task must be classification or regression."
        )

    if model_name not in models:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return models[model_name]


def train_candidate_model(
    X_train,
    y_train,
    model_name,
    task_type
):
    """
    Train one candidate model using a complete
    preprocessing and ML pipeline.
    """

    preprocessor = build_preprocessor(X_train)

    model = get_model(
        model_name,
        task_type
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    return pipeline


def train_and_save_model(
    X_train,
    y_train,
    model_name,
    task_type,
    model_directory="artifacts/models"
):
    """
    Train a model and save it using Joblib.
    """

    pipeline = train_candidate_model(
        X_train,
        y_train,
        model_name,
        task_type
    )

    Path(model_directory).mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        Path(model_directory)
        / f"{model_name}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path
    )

    return {
        "model_name": model_name,
        "model_path": str(model_path),
        "pipeline": pipeline,
        "status": "trained"
    }
