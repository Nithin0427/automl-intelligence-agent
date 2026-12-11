
"""
Preprocessing Module
--------------------

Automatically prepares numerical and categorical
features for machine learning.

Supports:
- Missing value handling
- Numerical feature scaling
- Categorical feature encoding
- Scikit-learn preprocessing pipelines
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)


def identify_feature_types(X: pd.DataFrame):
    """
    Identify numerical and categorical columns.

    Parameters:
        X: Feature DataFrame

    Returns:
        numeric_features
        categorical_features
    """

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    return numeric_features, categorical_features


def build_preprocessor(X: pd.DataFrame):
    """
    Build an automatic preprocessing pipeline.

    Numerical features:
        1. Missing values -> Median
        2. Scaling -> StandardScaler

    Categorical features:
        1. Missing values -> Most frequent
        2. Encoding -> OneHotEncoder

    Parameters:
        X: Training feature DataFrame

    Returns:
        ColumnTransformer
    """

    numeric_features, categorical_features = (
        identify_feature_types(X)
    )

    transformers = []

    # Numerical preprocessing
    if numeric_features:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        transformers.append(
            (
                "numerical",
                numeric_pipeline,
                numeric_features
            )
        )

    # Categorical preprocessing
    if categorical_features:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    if not transformers:
        raise ValueError(
            "No valid numerical or categorical features found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


def preprocess_dataset(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
):
    """
    Fit preprocessing on training data and
    transform both training and test data.

    This prevents preprocessing leakage.

    Parameters:
        X_train: Training features
        X_test: Testing features

    Returns:
        X_train_processed
        X_test_processed
        fitted_preprocessor
    """

    preprocessor = build_preprocessor(
        X_train
    )

    X_train_processed = (
        preprocessor.fit_transform(X_train)
    )

    X_test_processed = (
        preprocessor.transform(X_test)
    )

    return (
        X_train_processed,
        X_test_processed,
        preprocessor
    )
