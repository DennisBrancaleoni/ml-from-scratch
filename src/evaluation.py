# Cross-validation helpers shared by the baselines, the tuned models and the final evaluation

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, cross_validate

from src.config import INNER_SPLITS, SCORING


def run_cv(model, X, y, groups, cv):
    """Cross-validate a model and return one row of scores per test fold.

    model: estimator or Pipeline (cloned and fitted again in every fold)
    groups: group of every window (car, scenario or recording), used only to split the data.
    cv: splitter, e.g. LeaveOneGroupOut()
    Returns a DataFrame with the accuracy and the macro-F1 of every test fold """
    result = cross_validate(model, X, y, groups=groups, cv=cv, scoring=SCORING, n_jobs=-1)
    return pd.DataFrame({"accuracy": result["test_accuracy"],
                         "macro_f1": result["test_macro_f1"]})



def nested_cv(pipeline, grid, X, y, outer_groups, inner_groups, inner_splits=INNER_SPLITS):
    """Nested cross-validation with groups.

    Outer loop: LeaveOneGroupOut on outer_groups (e.g. car_id) -> test score on unseen groups.
    Inner loop: GridSearchCV with GroupKFold on inner_groups (e.g. recording_id), run only on
    the outer training part -> chooses the hyperparameters. The outer test set is never
    used to choose anything.

    pipeline: unfitted Pipeline (preprocessing + model)
    grid: dict of hyperparameters for GridSearchCV
    X: DataFrame of features; y: array of encoded labels
    outer_groups, inner_groups: Series aligned with X
    Returns (scores, predictions):
      scores: DataFrame with one row per outer fold
      predictions: Series with the test prediction of every window
                   (each window is in the test set of exactly one outer fold)
    """
    rows = []
    predictions = np.empty(len(y), dtype=int)

    for train, test in LeaveOneGroupOut().split(X, y, outer_groups):
        search = GridSearchCV(pipeline, grid, scoring="f1_macro",
                              cv=GroupKFold(n_splits=inner_splits),
                              return_train_score=True, n_jobs=-1)
        # groups= is required: GroupKFold splits the training windows by recording
        search.fit(X.iloc[train], y[train], groups=inner_groups.iloc[train])

        # best combination, already refitted on the whole outer training part
        pred = search.predict(X.iloc[test])
        predictions[test] = pred

        best = search.best_index_
        rows.append({
            "test_group": outer_groups.iloc[test].iloc[0],
            "best_params": search.best_params_,
            "train_f1": search.cv_results_["mean_train_score"][best],  # on the inner training folds
            "inner_f1": search.best_score_,                            # on the inner validation folds
            "test_accuracy": accuracy_score(y[test], pred),
            "test_macro_f1": f1_score(y[test], pred, average="macro"),
        })

    return pd.DataFrame(rows), pd.Series(predictions, index=X.index)