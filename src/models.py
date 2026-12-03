# Preprocessing pipeline, models, hyperparameter grids and ensembles

from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, SELECTION_C


def build_preprocessing(C=SELECTION_C):
    """Preprocessing pipeline: imputer -> scaler -> L1 feature selection.

    Every step learns from the training data only, because the pipeline is fitted
    inside each cross-validation fold.

    C: inverse of the L1 penalty strength (smaller C -> fewer features are kept).
    Returns an unfitted Pipeline; transform() gives a DataFrame with the kept columns.
    """
    # L1 logistic regression: coefficients of useless features become 0
    # SelectFromModel keeps the features whose coefficient is not (almost) 0
    selector = SelectFromModel(
        LogisticRegression(solver="saga", l1_ratio=1, C=C, max_iter=2000,
                           random_state=RANDOM_STATE),
        threshold=1e-5,
    )
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")), 
        ("scaler", StandardScaler()),                   # z-score: mean 0, std 1
        ("selector", selector),
    ])
    return pipeline.set_output(transform="pandas")      # keep the column names


def build_pipeline(model):
    """Full pipeline: preprocessing (imputer -> scaler -> L1 selection) followed by a classifier.

    model: unfitted scikit-learn classifier.
    Returns an unfitted Pipeline with two steps, "prep" and "model".
    """
    return Pipeline([("prep", build_preprocessing()), ("model", model)])


def build_knn():
    # KNN: k and the vote weights are chosen by the grid search
    return build_pipeline(KNeighborsClassifier())


def build_mlp():
    # MLP: ReLU and the Adam solver are the scikit-learn defaults.
    # No early_stopping: its internal validation split is random, so neighbouring
    # (almost identical) windows would end up on both sides -> data leakage
    return build_pipeline(MLPClassifier(max_iter=1000, random_state=RANDOM_STATE))


def build_rf():
    # Random Forest: the scaler is not needed by trees, but it does no harm,
    # so the same preprocessing is kept for all models.
    # class_weight="balanced" gives more weight to the less frequent classes
    return build_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                 random_state=RANDOM_STATE))


# Hyperparameter grids for GridSearchCV.
# Names follow the pipeline steps: "<step>__<parameter>".
# "prep__selector__estimator__C" is the C of the L1 logistic regression inside SelectFromModel
# (smaller C -> stronger penalty -> fewer features).
KNN_GRID = {
    "prep__selector__estimator__C": [0.01, 0.1],
    "model__n_neighbors": [5, 11, 21, 51],
    "model__weights": ["uniform", "distance"],
}

MLP_GRID = {
    "prep__selector__estimator__C": [0.01, 0.1],
    "model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
    "model__alpha": [0.0001, 0.01],  # L2 (Ridge) penalty, lesson Regularization
}

RF_GRID = {
    "prep__selector__estimator__C": [0.01, 0.1],
    "model__max_depth": [None, 10, 20],  # None = trees grow until the leaves are pure
    "model__min_samples_leaf": [1, 5],
}

def build_tree():
    # Single decision tree (lesson Trees): the reference for bagging.
    # class_weight="balanced" as in the Random Forest, so the comparison is fair
    return build_pipeline(DecisionTreeClassifier(class_weight="balanced",
                                                 random_state=RANDOM_STATE))


def build_bagging():
    # Bagging (lesson Trees): 100 trees, each trained on a bootstrap sample of the training
    # windows; the final prediction is their vote. Unlike the Random Forest, every tree
    # can use all the features at every split
    tree = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    return build_pipeline(BaggingClassifier(estimator=tree, n_estimators=100,
                                            random_state=RANDOM_STATE))


TREE_GRID = {
    "prep__selector__estimator__C": [0.01, 0.1],
    "model__max_depth": [None, 10],   # None = full tree (high variance), 10 = pruned tree
}

BAGGING_GRID = {
    "prep__selector__estimator__C": [0.01, 0.1],   # full trees: bagging is meant to reduce their variance
}
