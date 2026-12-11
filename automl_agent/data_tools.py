
"""
Data Tools Module
-----------------

Provides the Python tools used by the
AutoML Intelligence Agent.

This module connects:
- Dataset inspection
- Dataset profiling
- Task configuration
- Model training
- Model evaluation
- Model selection
- Artifact generation
"""

import json
import uuid

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from automl_agent.model_trainer import (
    split_dataset,
    train_candidate_model
)

from automl_agent.evaluator import (
    evaluate_model,
    calculate_selection_score
)


class DatasetWorkspace:
    """
    Maintains the state of one AutoML experiment.
    """

    def __init__(
        self,
        dataframe,
        target_column,
        objective,
        artifact_dir="artifacts",
        task_preference="Let the agent decide",
        metric_preference="Let the agent decide"
    ):

        self.df = dataframe.copy()

        self.target = target_column

        self.objective = objective

        self.artifact_dir = Path(
            artifact_dir
        )

        self.task_preference = task_preference

        self.metric_preference = metric_preference

        self.task_type = None

        self.experiments = []

        self.saved_model_path = None

        self.report_path = None

        self.run_id = uuid.uuid4().hex[:10]

        self._split_cache = None

        self._trained_models = {}

        self.artifact_dir.joinpath(
            "models"
        ).mkdir(parents=True, exist_ok=True)

        self.artifact_dir.joinpath(
            "reports"
        ).mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # TOOL 1: INSPECT DATASET
    # ----------------------------------

    def inspect_dataset(self):
        """
        Inspect dataset structure and target.
        """

        return {
            "rows": int(len(self.df)),

            "columns": int(len(self.df.columns)),

            "column_names": [
                str(c) for c in self.df.columns
            ],

            "data_types": {
                str(k): str(v)
                for k, v in self.df.dtypes.items()
            },

            "target_column": self.target,

            "target_dtype": str(
                self.df[self.target].dtype
            ),

            "target_unique_values": int(
                self.df[self.target].nunique()
            ),

            "target_sample_values": (
                self.df[self.target]
                .dropna()
                .astype(str)
                .head(8)
                .tolist()
            ),

            "objective": self.objective,

            "task_preference": self.task_preference
        }

    # ----------------------------------
    # TOOL 2: PROFILE DATASET
    # ----------------------------------

    def profile_dataset(self):
        """
        Analyze data quality and statistics.
        """

        missing = self.df.isna().sum()

        numeric = self.df.select_dtypes(
            include=np.number
        )

        categorical = self.df.select_dtypes(
            exclude=np.number
        )

        outlier_counts = {}

        for column in numeric.columns:

            series = numeric[column].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)

            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            outlier_counts[str(column)] = int(
                (
                    (series < lower) |
                    (series > upper)
                ).sum()
            )

        return {
            "missing_values": {
                str(k): int(v)
                for k, v in missing.items()
            },

            "duplicate_rows": int(
                self.df.duplicated().sum()
            ),

            "numeric_columns": (
                numeric.columns.astype(str).tolist()
            ),

            "categorical_columns": (
                categorical.columns.astype(str).tolist()
            ),

            "numeric_summary": (
                numeric.describe()
                .replace({np.nan: None})
                .to_dict()
            ),

            "outlier_counts": outlier_counts,

            "target_missing_values": int(
                self.df[self.target].isna().sum()
            )
        }

    # ----------------------------------
    # TOOL 3: CONFIGURE TASK
    # ----------------------------------

    def configure_task(self, task_type):
        """
        Configure classification or regression.
        """

        task_type = task_type.lower().strip()

        if task_type not in [
            "classification",
            "regression"
        ]:

            raise ValueError(
                "Task must be classification or regression."
            )

        if self.task_preference != "Let the agent decide":

            requested = self.task_preference.lower()

            if requested != task_type:

                raise ValueError(
                    f"User selected {requested}, "
                    f"but agent requested {task_type}."
                )

        self.task_type = task_type

        self._split_cache = None

        return {
            "status": "configured",
            "task_type": task_type,
            "target": self.target
        }

    # ----------------------------------
    # INTERNAL: PREPARE DATA
    # ----------------------------------

    def _prepare_data(self):
        """
        Prepare one consistent train/test split.
        """

        if self._split_cache is not None:
            return self._split_cache

        if self.task_type is None:

            raise ValueError(
                "Configure task before training."
            )

        data = self.df.dropna(
            subset=[self.target]
        ).copy()

        if data.empty:

            raise ValueError(
                "Target column contains no valid values."
            )

        X = data.drop(
            columns=[self.target]
        )

        y = data[self.target]

        if X.shape[1] == 0:

            raise ValueError(
                "No feature columns available."
            )

        if self.task_type == "regression":

            y = pd.to_numeric(
                y,
                errors="coerce"
            )

            valid = y.notna()

            X = X.loc[valid]

            y = y.loc[valid]

        if len(X) < 10:

            raise ValueError(
                "At least 10 usable rows are required."
            )

        self._split_cache = split_dataset(
            X,
            y,
            self.task_type
        )

        return self._split_cache

    # ----------------------------------
    # TOOL 4: TRAIN MODEL
    # ----------------------------------

    def train_model(self, model_name):
        """
        Train and evaluate one candidate model.
        """

        allowed_models = {

            "classification": [
                "logistic_regression",
                "random_forest",
                "decision_tree"
            ],

            "regression": [
                "ridge",
                "random_forest",
                "decision_tree"
            ]
        }

        if self.task_type is None:

            raise ValueError(
                "Configure task before training."
            )

        if model_name not in allowed_models[self.task_type]:

            raise ValueError(
                f"Model {model_name} is not allowed "
                f"for {self.task_type}."
            )

        if model_name in self._trained_models:

            return {
                "status": "already_trained",
                "model_name": model_name
            }

        X_train, X_test, y_train, y_test = (
            self._prepare_data()
        )

        pipeline = train_candidate_model(
            X_train,
            y_train,
            model_name,
            self.task_type
        )

        predictions = pipeline.predict(
            X_test
        )

        metrics = evaluate_model(
            y_test,
            predictions,
            self.task_type
        )

        preferred = self.metric_preference.lower()

        metric_map = {
            "let the agent decide": "auto",
            "f1 weighted": "f1_weighted",
            "accuracy": "accuracy",
            "rmse": "rmse",
            "mae": "mae",
            "r²": "r2",
            "r2": "r2"
        }

        preferred_metric = metric_map.get(
            preferred,
            "auto"
        )

        selection = calculate_selection_score(
            metrics,
            self.task_type,
            preferred_metric
        )

        model_path = (
            self.artifact_dir
            / "models"
            / f"{self.run_id}_{model_name}.joblib"
        )

        joblib.dump(
            {
                "pipeline": pipeline,
                "target": self.target,
                "task_type": self.task_type,
                "feature_columns": X_train.columns.tolist(),
                "model_name": model_name,
                "metrics": metrics
            },
            model_path
        )

        result = {
            "model_name": model_name,

            **metrics,

            "selection_metric": selection[
                "selection_metric"
            ],

            "selection_score": selection[
                "selection_score"
            ],

            "model_path": str(model_path),

            "train_rows": int(len(X_train)),

            "test_rows": int(len(X_test))
        }

        self.experiments.append(result)

        self._trained_models[model_name] = pipeline

        return {
            "status": "trained_and_evaluated",
            **result
        }

    # ----------------------------------
    # TOOL 5: GET RESULTS
    # ----------------------------------

    def get_experiment_results(self):
        """
        Return all candidate model results.
        """

        return {
            "task_type": self.task_type,

            "total_experiments": len(
                self.experiments
            ),

            "experiments": self.experiments
        }

    # ----------------------------------
    # TOOL 6: SAVE BEST MODEL
    # ----------------------------------

    def save_best_model(self):
        """
        Select and save the best candidate model.
        """

        if not self.experiments:

            raise ValueError(
                "No trained models available."
            )

        best = max(
            self.experiments,
            key=lambda x: x["selection_score"]
        )

        self.saved_model_path = best[
            "model_path"
        ]

        report = {
            "run_id": self.run_id,

            "objective": self.objective,

            "target": self.target,

            "task_type": self.task_type,

            "selected_model": best[
                "model_name"
            ],

            "selection_metric": best[
                "selection_metric"
            ],

            "experiments": self.experiments,

            "evaluation_note": (
                "Metrics use one held-out test split. "
                "Further cross-validation and external "
                "validation are recommended."
            )
        }

        report_path = (
            self.artifact_dir
            / "reports"
            / f"{self.run_id}_report.json"
        )

        report_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8"
        )

        self.report_path = str(
            report_path
        )

        return {
            "status": "saved",

            "selected_model": best[
                "model_name"
            ],

            "selection_metric": best[
                "selection_metric"
            ],

            "selection_score": best[
                "selection_score"
            ],

            "model_path": self.saved_model_path,

            "report_path": self.report_path
        }
