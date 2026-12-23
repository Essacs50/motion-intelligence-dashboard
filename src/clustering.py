"""K-means clustering (the course's unsupervised part).

Same rule as the classifiers: the scaler is fitted on the training split only,
the test split is only ever transformed and predicted. K-means is unsupervised,
so the activity labels are never used to fit it - they are used afterwards, only
to judge how well the clusters line up with the real activities.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ACTIVITY_NAMES, RANDOM_STATE
from .preprocessing import Winsorizer


def build_pipeline(n_clusters: int = 6, n_init: int = 10) -> Pipeline:
    """winsorise -> standardise -> K-means."""
    return Pipeline([
        ("winsor", Winsorizer()),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, n_init=n_init, random_state=RANDOM_STATE)),
    ])


def scan_k(X, k_range=range(2, 10), sample_size: int = 2500) -> list[dict]:
    """Elbow (inertia) and silhouette for each candidate k."""
    rng = np.random.RandomState(RANDOM_STATE)
    rows = []
    for k in k_range:
        pipe = build_pipeline(k, n_init=5).fit(X)
        Z = pipe.named_steps["scaler"].transform(pipe.named_steps["winsor"].transform(X))
        labels = pipe.named_steps["kmeans"].labels_
        idx = rng.choice(len(Z), size=min(sample_size, len(Z)), replace=False)
        rows.append({
            "k": int(k),
            "inertia": round(float(pipe.named_steps["kmeans"].inertia_), 1),
            "silhouette": round(float(silhouette_score(Z[idx], labels[idx])), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(Z, labels)), 1),
            "davies_bouldin": round(float(davies_bouldin_score(Z, labels)), 4),
        })
    return rows


def evaluate(pipe, X_test, y_test) -> dict:
    labels = pipe.predict(X_test)
    Z = pipe.named_steps["scaler"].transform(pipe.named_steps["winsor"].transform(X_test))
    return {
        "n_clusters": int(pipe.named_steps["kmeans"].n_clusters),
        "silhouette": round(float(silhouette_score(Z, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(Z, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(Z, labels)), 1),
        "adjusted_rand_index": round(float(adjusted_rand_score(y_test, labels)), 4),
        "normalized_mutual_info": round(float(normalized_mutual_info_score(y_test, labels)), 4),
        "inertia": round(float(pipe.named_steps["kmeans"].inertia_), 1),
    }


def describe_clusters(labels, y_true) -> list[dict]:
    """For each cluster: its size and the share of each real activity in it."""
    out = []
    for c in sorted(set(labels.tolist())):
        mask = labels == c
        counts = {ACTIVITY_NAMES[a]: int(np.sum(y_true[mask] == a)) for a in ACTIVITY_NAMES}
        total = int(mask.sum())
        dominant = max(counts, key=counts.get)
        out.append({
            "cluster": int(c),
            "size": total,
            "dominant_activity": dominant,
            "dominant_share": round(counts[dominant] / total, 3),
            "activity_counts": counts,
        })
    return out


def crosstab(labels, y_true) -> list[list[int]]:
    rows = []
    for c in sorted(set(labels.tolist())):
        rows.append([int(c)] + [int(np.sum((labels == c) & (y_true == a))) for a in sorted(ACTIVITY_NAMES)])
    return rows
