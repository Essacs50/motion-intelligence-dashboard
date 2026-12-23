"""SVM — the part owned by Youssef Sayed.

Just the classifier factory. The pipeline around it (cleaning, scaling, the
grouped cross-validation) lives in src/models.py and is shared by every model.
"""
from __future__ import annotations

from sklearn.svm import SVC

from .config import RANDOM_STATE


def make_svm(C: float = 1.0, kernel: str = "rbf", gamma="scale",
             probability: bool = False) -> SVC:
    """Support vector machine with the RBF kernel.

    C     : how hard the model fights every training point (1 won on grouped CV).
    gamma : "scale" = 1 / (n_features * X.var()), the scikit-learn default.
    """
    return SVC(C=C, kernel=kernel, gamma=gamma, probability=probability,
               random_state=RANDOM_STATE)
