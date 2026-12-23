"""KNN and SVM: one function per algorithm, plus the shared pipeline.

Each model is a scikit-learn ``Pipeline`` holding *everything* that learns from
data - the winsorisation limits, the scaler, the optional PCA, and the
classifier.  Fitting the whole pipeline inside a cross-validation fold is what
guarantees no leakage: the scaler never sees a validation or test row.

Adding an algorithm from a coming lecture means adding one ``make_*`` function
here and one line to ``MODELS``; nothing else in the project changes.
"""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_CV_SPLITS, RANDOM_STATE
from .knn import make_knn
from .preprocessing import Winsorizer
from .reduction import make_reducer
from .svm import make_svm


# ------------------------------------------------------------------ models
MODELS = {
    "knn": (make_knn, "KNN"),
    "svm": (make_svm, "SVM (RBF)"),
}


def build_pipeline(algorithm: str, reduction=("none", None), **clf_kwargs) -> Pipeline:
    """winsorise -> standardise -> (optional PCA) -> classify."""
    if algorithm not in MODELS:
        raise ValueError(f"unknown algorithm {algorithm!r}; known: {sorted(MODELS)}")
    factory, _ = MODELS[algorithm]
    steps = [("winsor", Winsorizer()), ("scaler", StandardScaler())]
    kind, n_components = reduction
    reducer = make_reducer(kind, n_components)
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("clf", factory(**clf_kwargs)))
    return Pipeline(steps)


# ---------------------------------------------------------- cross-validation
def make_cv(n_splits: int = N_CV_SPLITS) -> StratifiedGroupKFold:
    """Cross-validation that keeps each volunteer in exactly one fold.

    Windows from the same person are strongly correlated. A plain KFold would
    put some windows of a volunteer in training and others in validation, so the
    model could recognise the person instead of the activity and the score would
    look better than it really is. Grouping by subject id prevents that.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def grid_search(estimator, grid: dict, X, y, groups, n_jobs: int = 2):
    search = GridSearchCV(
        estimator, param_grid=grid,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        refit="f1_macro", cv=make_cv(), n_jobs=n_jobs, return_train_score=False,
    )
    search.fit(X, y, groups=groups)
    return search


def cv_scores(estimator, X, y, groups, n_jobs: int = 1) -> dict:
    scores = cross_validate(
        estimator, X, y, groups=groups, cv=make_cv(),
        scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"],
        n_jobs=n_jobs, return_train_score=False,
    )
    out = {}
    for metric in ("accuracy", "f1_macro", "precision_macro", "recall_macro"):
        key = f"test_{metric}"
        out[metric] = round(float(scores[key].mean()), 4)
        out[f"{metric}_std"] = round(float(scores[key].std()), 4)
    out["fold_scores_accuracy"] = [round(float(v), 4) for v in scores["test_accuracy"]]
    out["fold_scores_f1_macro"] = [round(float(v), 4) for v in scores["test_f1_macro"]]
    out["fit_seconds_total"] = round(float(scores["fit_time"].sum()), 1)
    return out
