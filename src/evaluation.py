# Cross-validation helpers shared by the baselines, the tuned models and the final evaluation

import pandas as pd
from sklearn.model_selection import cross_validate

from src.config import SCORING


def run_cv(model, X, y, groups, cv):
    """Cross-validate a model and return one row of scores per test fold.

    model: estimator or Pipeline (cloned and fitted again in every fold)
    groups: group of every window (car, scenario or recording), used only to split the data.
    cv: splitter, e.g. LeaveOneGroupOut()
    Returns a DataFrame with the accuracy and the macro-F1 of every test fold """
    result = cross_validate(model, X, y, groups=groups, cv=cv, scoring=SCORING, n_jobs=-1)
    return pd.DataFrame({"accuracy": result["test_accuracy"],
                         "macro_f1": result["test_macro_f1"]})