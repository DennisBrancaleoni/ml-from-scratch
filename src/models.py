# Preprocessing pipeline, models, hyperparameter grids and ensembles

from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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