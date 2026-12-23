"""The two team-designed features, and what they actually buy us.

Feature 1 - Jerk Index (JI): mean |change of total acceleration| divided by the
mean total acceleration of the same window. Sharp, abrupt motion scores high;
sitting, standing and laying score near zero.
Feature 2 - Angular-Linear Coupling (ALC): correlation between the body
acceleration magnitude and the body rotation magnitude inside the window.
Stairs rotate and translate the phone together; flat walking is mostly linear.

Both are computed per window from the raw 128-sample signals, so they use no
label and no statistic fitted on other windows. This script measures the effect:
the same tuned KNN and SVM with and without the two columns.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluation as ev
from src.config import FIGURES_DIR, RESULTS_DIR
from src.custom_features import build_custom_features
from src.data_loader import load_dataset
from src.models import build_pipeline, cv_scores

KNN = {"n_neighbors": 21, "weights": "distance", "p": 1}
SVM = {"C": 1, "gamma": "scale"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


train, test = load_dataset(with_raw=True)
f_train = build_custom_features(train.raw)
f_test = build_custom_features(test.raw)

dynamic = np.isin(train.y, [1, 2, 3])
static = np.isin(train.y, [4, 5, 6])
stats = {
    "features": ["jerk_index", "angular_linear_coupling"],
    "jerk_index": {
        "static_mean": round(float(f_train.jerk_index[static].mean()), 4),
        "dynamic_mean": round(float(f_train.jerk_index[dynamic].mean()), 4),
        "ratio": round(float(f_train.jerk_index[dynamic].mean() /
                             f_train.jerk_index[static].mean()), 1),
    },
    "angular_linear_coupling": {
        "walking": round(float(f_train.angular_linear_coupling[train.y == 1].mean()), 4),
        "upstairs": round(float(f_train.angular_linear_coupling[train.y == 2].mean()), 4),
        "downstairs": round(float(f_train.angular_linear_coupling[train.y == 3].mean()), 4),
    },
    "correlation_between_the_two": round(float(np.corrcoef(
        f_train.jerk_index, f_train.angular_linear_coupling)[0, 1]), 3),
}
log(json.dumps(stats["jerk_index"]))

X_base, Xt_base = train.X, test.X
X_plus = pd.concat([train.X.reset_index(drop=True), f_train], axis=1)
Xt_plus = pd.concat([test.X.reset_index(drop=True), f_test], axis=1)

rows = []
for name, params in (("KNN", KNN), ("SVM (RBF)", SVM)):
    algo = "knn" if name == "KNN" else "svm"
    for label, X, Xt in (("540 published features", X_base, Xt_base),
                         ("540 + 2 team features", X_plus, Xt_plus)):
        t0 = time.time()
        cv = cv_scores(build_pipeline(algo, **params), X, train.y, train.subjects)
        test_f1 = ev.compute_metrics(
            test.y, build_pipeline(algo, **params).fit(X, train.y).predict(Xt))["f1_macro"]
        rows.append({"model": name, "features": label, "cv_f1_macro": cv["f1_macro"],
                     "cv_f1_macro_std": cv["f1_macro_std"], "test_f1_macro": round(test_f1, 4),
                     "seconds": round(time.time() - t0, 1)})
        log(f"  {name} [{label}]: CV {cv['f1_macro']:.4f} test {test_f1:.4f}")

out = {"stats": stats, "ablation": rows,
       "ranges": {
           "jerk_index": [round(float(f_train.jerk_index.min()), 4),
                          round(float(f_train.jerk_index.max()), 4)],
           "angular_linear_coupling": [round(float(f_train.angular_linear_coupling.min()), 4),
                                       round(float(f_train.angular_linear_coupling.max()), 4)],
       }}
ev.save_json(out, RESULTS_DIR / "team_features.json")
ev.plot_custom_feature_distributions(f_train, train.y, FIGURES_DIR / "team_features.png")
np.savez_compressed(RESULTS_DIR / "team_features_cache.npz",
                    train=f_train.to_numpy(dtype=np.float32),
                    test=f_test.to_numpy(dtype=np.float32))
log("done")
