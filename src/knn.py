"""KNN — the part owned by Ahmed Al-Sauody (Saudi).

Just the classifier factory. The pipeline around it (cleaning, scaling, the
grouped cross-validation) lives in src/models.py and is shared by every model.
"""
from __future__ import annotations

from sklearn.neighbors import KNeighborsClassifier


def make_knn(n_neighbors: int = 21, weights: str = "distance", p: int = 1) -> KNeighborsClassifier:
    """K-nearest neighbours.

    n_neighbors : how many neighbours vote (21 won on grouped CV).
    weights     : "distance" gives closer neighbours more weight.
    p           : 2 = Euclidean, 1 = Manhattan (Manhattan won here).
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, p=p)
