# Cross-validation helpers shared by the baselines, the tuned models and the final evaluation

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, cross_validate
from src.config import CLASS_ORDER, INNER_SPLITS, SCORING
from sklearn.ensemble import VotingClassifier
from src.models import build_knn, build_mlp, build_rf
from sklearn.metrics import ConfusionMatrixDisplay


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


def voting_cv(scores_knn, scores_mlp, scores_rf, X, y, outer_groups):
    """Soft voting of the tuned KNN, MLP and Random Forest, with the same leave-one-group-out folds.

    scores_knn, scores_mlp, scores_rf: tables returned by nested_cv (one row per outer fold).
    In every fold each model uses the hyperparameters chosen by the inner validation of
    that same fold, so the test group is never used to choose anything.
    Returns (scores, predictions), like nested_cv.
    """
    rows = []
    predictions = np.empty(len(y), dtype=int)

    for k, (train, test) in enumerate(LeaveOneGroupOut().split(X, y, outer_groups)):
        test_group = outer_groups.iloc[test].iloc[0]
        # the three tables must refer to the same folds, in the same order
        for s in (scores_knn, scores_mlp, scores_rf):
            assert s.loc[k, "test_group"] == test_group

        # set_params(**params) sets on the pipeline every hyperparameter of the dict params
        knn = build_knn().set_params(**scores_knn.loc[k, "best_params"])
        mlp = build_mlp().set_params(**scores_mlp.loc[k, "best_params"])
        rf = build_rf().set_params(**scores_rf.loc[k, "best_params"])

        # soft voting: average of the class probabilities predicted by the three models
        voting = VotingClassifier([("knn", knn), ("mlp", mlp), ("rf", rf)],
                                  voting="soft", n_jobs=-1)
        voting.fit(X.iloc[train], y[train])

        pred = voting.predict(X.iloc[test])
        predictions[test] = pred
        rows.append({
            "test_group": test_group,
            "test_accuracy": accuracy_score(y[test], pred),
            "test_macro_f1": f1_score(y[test], pred, average="macro"),
        })

    return pd.DataFrame(rows), pd.Series(predictions, index=X.index)

def plot_confusion(y_true, y_pred, ax, title, normalize=None):
    """Confusion matrix of encoded labels (0, 1, 2) drawn on a matplotlib axis.

    normalize: None to show counts, "true" to show the share of each true class
               (every row sums to 1).
    """
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1, 2], display_labels=CLASS_ORDER,
        normalize=normalize, values_format=".2f" if normalize else "d",
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted surface")
    ax.set_ylabel("True surface")


def rf_feature_importance(scores_rf, X, y, outer_groups):
    """Impurity-based feature importance of the tuned Random Forest, averaged over the outer folds.

    In every fold the Random Forest is refitted on the training groups only, with the
    hyperparameters chosen in that fold (section 6). Features removed by the L1 selection
    get importance 0 in that fold.
    Returns a DataFrame with one row per feature, one column per fold and the column "mean",
    sorted by the mean (most important first).
    """
    table = pd.DataFrame(index=X.columns)
    for k, (train, test) in enumerate(LeaveOneGroupOut().split(X, y, outer_groups)):
        assert scores_rf.loc[k, "test_group"] == outer_groups.iloc[test].iloc[0]

        rf = build_rf().set_params(**scores_rf.loc[k, "best_params"])
        rf.fit(X.iloc[train], y[train])

        kept = rf.named_steps["prep"].get_feature_names_out()   # features left after the L1 selection
        importance = pd.Series(rf.named_steps["model"].feature_importances_, index=kept)
        table[f"fold_{k}"] = importance.reindex(X.columns, fill_value=0)

    table["mean"] = table.mean(axis=1)
    return table.sort_values("mean", ascending=False)


def compare_feature_sets(feature_sets, X, y, groups, cv):
    """Same untuned models on different subsets of features (controlled comparison).

    The models are the default KNN of section 5 (k = 5) and the default Random Forest,
    each inside the usual preprocessing pipeline; only the features change.
    feature_sets: dict name -> list of column names of X
    Returns a DataFrame with one row per (feature set, model): number of features,
    mean and std of the test macro-F1 and the macro-F1 of every fold.
    """
    rows = []
    for name, columns in feature_sets.items():
        for model_name, model in [("KNN", build_knn()), ("Random Forest", build_rf())]:
            scores = run_cv(model, X[columns], y, groups, cv)
            rows.append({
                "features": name,
                "model": model_name,
                "n_features": len(columns),
                "macro_f1_mean": scores["macro_f1"].mean(),
                "macro_f1_std": scores["macro_f1"].std(),
                "per_fold": scores["macro_f1"].round(3).tolist(),
            })
    return pd.DataFrame(rows)
