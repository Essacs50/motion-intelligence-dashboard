"""Step 3: K-means - choose k, fit, judge against the real activities.

    python -m src.train_kmeans
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.decomposition import PCA

from . import evaluation as ev
from .clustering import build_pipeline, crosstab, describe_clusters, evaluate, scan_k
from .config import ACTIVITY_NAMES, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from .data_loader import load_dataset


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> dict:
    train, test = load_dataset(with_raw=False)
    X, Xt = train.X, test.X

    log("scanning k = 2..9 (inertia + silhouette)")
    scan = scan_k(X)
    for row in scan:
        log(f"  k={row['k']}: inertia={row['inertia']:.0f} silhouette={row['silhouette']:.4f} "
            f"CH={row['calinski_harabasz']:.0f}")
    ev.plot_elbow(scan, FIGURES_DIR / "kmeans_elbow.png")

    best_k = 6   # matches the six activities; the scan is the evidence
    log(f"fitting K-means with k={best_k} on the 21 training volunteers")
    pipe = build_pipeline(best_k, n_init=10).fit(X)
    metrics = evaluate(pipe, Xt, test.y)
    labels = pipe.predict(Xt)
    metrics["clusters"] = describe_clusters(labels, test.y)
    metrics["crosstab"] = crosstab(labels, test.y)
    metrics["scan"] = scan
    metrics["chosen_k"] = best_k
    metrics["activity_names"] = {str(k): v for k, v in ACTIVITY_NAMES.items()}
    log(f"  silhouette={metrics['silhouette']} ARI={metrics['adjusted_rand_index']} "
        f"NMI={metrics['normalized_mutual_info']}")
    for c in metrics["clusters"]:
        log(f"  cluster {c['cluster']}: n={c['size']} mostly {c['dominant_activity']} "
            f"({c['dominant_share']:.0%})")

    joblib.dump(pipe, MODELS_DIR / "kmeans_pipeline.joblib", compress=3)
    ev.save_json(metrics, RESULTS_DIR / "kmeans.json")

    # 2-D views: by cluster, and by the true activity for comparison
    Z = PCA(n_components=2, random_state=42).fit_transform(
        pipe.named_steps["scaler"].transform(pipe.named_steps["winsor"].transform(Xt)))
    ev.plot_clusters(Z, labels, FIGURES_DIR / "kmeans_clusters.png",
                     title="K-means clusters (k=6) on the 9 test volunteers")
    ev.plot_pca_scatter(Z, test.y, FIGURES_DIR / "test_activities_pca.png")
    return metrics


if __name__ == "__main__":
    main()
