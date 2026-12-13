import os
import sys

import dill
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.exceptions import CustomException
from src.logger import logging


def evaluate_model(model, param_grid, X_train, y_train, model_name, n_splits=5):
    try:
        y_train = np.asarray(y_train).ravel()
        if y_train.size < n_splits:
            raise ValueError(
                f"At least {n_splits} training samples are required for "
                "StratifiedKFold."
            )

        bin_count = min(5, y_train.size // n_splits)
        stratification_labels = None
        while bin_count >= 2:
            quantile_edges = np.unique(
                np.quantile(y_train, np.linspace(0, 1, bin_count + 1))
            )
            labels = np.digitize(y_train, quantile_edges[1:-1])
            counts = np.bincount(labels)
            if counts.size > 1 and counts.min() >= n_splits:
                stratification_labels = labels
                break
            bin_count -= 1

        if stratification_labels is None:
            raise ValueError(
                "Unable to create target bins with enough samples for "
                f"{n_splits}-fold stratification."
            )

        stratified_kfold = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42,
        )
        cv_splits = list(
            stratified_kfold.split(np.zeros(y_train.shape[0]), stratification_labels)
        )
        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring="r2",
            cv=cv_splits,
            refit=False,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        model.set_params(**search.best_params_)
        model.fit(X_train, y_train)
        logging.info(
            "%s best CV R2: %.4f; best parameters: %s",
            model_name,
            search.best_score_,
            search.best_params_,
        )
        return float(search.best_score_)
    except Exception as e:
        raise CustomException(e, sys) from e


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys) from e