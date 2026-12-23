"""Step 1 of the project: the data itself.

Loads UCI HAR, audits what it contains, cleans it, splits it, and fits the
scaler on the training set only.  Nothing else - the classifiers come later.

    python -m src.train
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import evaluation as ev
from .config import ACTIVITY_NAMES, ACTIVITY_NAMES_AR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from .data_loader import load_dataset
from .preprocessing import cleaning_report, drop_uninformative


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def feature_families(columns) -> dict:
    """How the 561 published features are built (mean / std / other)."""
    counts = {"mean": 0, "std": 0, "other": 0}
    for name in columns:
        if "-mean()" in name or name.endswith("-mean()"):
            counts["mean"] += 1
        elif "-std()" in name:
            counts["std"] += 1
        else:
            counts["other"] += 1
    return counts


def main() -> dict:
    log("loading UCI HAR")
    # The raw 128-sample windows are only needed for one figure; if the
    # Inertial Signals files are missing the data step still runs.
    try:
        train, test = load_dataset(with_raw=True)
    except FileNotFoundError:
        train, test = load_dataset(with_raw=False)
        log("raw signal files missing - skipping the raw-window figure")
    log(f"train={len(train)} test={len(test)}")

    report = cleaning_report(train.X, test.X)
    X_train, X_test, dropped = drop_uninformative(train.X, test.X, report)
    log(f"dropped {len(dropped)} duplicated columns -> {X_train.shape[1]} features")

    # ------------------------------------------------ scaling: train only
    scaler = StandardScaler().fit(X_train)          # <-- fitted on TRAIN only
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)

    probe = "tBodyAcc-mean()-X"
    before = {
        "train_mean": float(X_train[probe].mean()),
        "train_std": float(X_train[probe].std()),
        "test_mean": float(X_test[probe].mean()),
        "test_std": float(X_test[probe].std()),
    }
    after = {
        "train_mean": float(Xtr_s[:, X_train.columns.get_loc(probe)].mean()),
        "train_std": float(Xtr_s[:, X_train.columns.get_loc(probe)].std()),
        "test_mean": float(Xte_s[:, X_train.columns.get_loc(probe)].mean()),
        "test_std": float(Xte_s[:, X_train.columns.get_loc(probe)].std()),
    }

    minmax = MinMaxScaler().fit(X_train)
    summary = {
        "dataset": {
            "name": "UCI HAR (Human Activity Recognition Using Smartphones)",
            "source": "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
            "train_windows": len(train),
            "test_windows": len(test),
            "n_features": int(train.X.shape[1]),
            "n_features_after_cleaning": int(X_train.shape[1]),
            "n_activities": len(ACTIVITY_NAMES),
            "activities": {ACTIVITY_NAMES[k]: ACTIVITY_NAMES_AR[v]
                           for k, v in ACTIVITY_NAMES.items()},
            "train_subjects": sorted(np.unique(train.subjects).tolist()),
            "test_subjects": sorted(np.unique(test.subjects).tolist()),
            "subject_overlap": sorted(set(train.subjects.tolist()) & set(test.subjects.tolist())),
            "windows_per_second": 50,
            "samples_per_window": int(train.raw.shape[1]) if train.raw is not None else 128,
            "window_seconds": 2.56,
            "raw_channels": int(train.raw.shape[2]) if train.raw is not None else 9,
            "class_counts_train": pd.Series(train.y).value_counts().sort_index().to_dict(),
            "class_counts_test": pd.Series(test.y).value_counts().sort_index().to_dict(),
            "feature_families": feature_families(train.X.columns),
        },
        "cleaning": {
            "n_constant_columns": len(report["constant_columns"]),
            "n_duplicate_columns": len(report["duplicate_columns"]),
            "dropped_columns": dropped,
            "nan_train": report["nan_train"],
            "nan_test": report["nan_test"],
            "inf_train": report["inf_train"],
            "outlier_values_pct_3iqr": report["outlier_values_pct"],
            "winsor_limits_pct": [1.0, 99.0],
        },
        "scaling": {
            "scaler": "StandardScaler (z-score), fitted on the training split only",
            "probe_feature": probe,
            "before": {k: round(v, 4) for k, v in before.items()},
            "after": {k: round(v, 4) for k, v in after.items()},
            "minmax_check": {
                "train_min": round(float(minmax.transform(X_train).min()), 4),
                "train_max": round(float(minmax.transform(X_train).max()), 4),
                "test_below_0_pct": round(float((minmax.transform(X_test) < 0).mean() * 100), 3),
                "test_above_1_pct": round(float((minmax.transform(X_test) > 1).mean() * 100), 3),
            },
        },
        "split": {
            "strategy": "official subject-disjoint split (21 volunteers train / 9 test)",
            "train_windows": len(train),
            "test_windows": len(test),
            "train_share_pct": round(100 * len(train) / (len(train) + len(test)), 2),
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ------------------------------------------------------------ figures
    ev.plot_class_balance(train.y, test.y, FIGURES_DIR / "class_balance.png")
    if train.raw is not None:
        ev.plot_raw_window(train.raw, train.y, FIGURES_DIR / "raw_window.png")
    ev.plot_scaling_effect(X_train[probe].to_numpy(),
                           Xtr_s[:, X_train.columns.get_loc(probe)],
                           Xte_s[:, X_train.columns.get_loc(probe)],
                           probe, FIGURES_DIR / "scaling_effect.png")

    ev.save_json(summary, RESULTS_DIR / "data_summary.json")
    (MODELS_DIR / "preprocess_meta.json").write_text(json.dumps({
        "kept_columns": list(X_train.columns),
        "dropped_columns": dropped,
        "activity_names": {str(k): v for k, v in ACTIVITY_NAMES.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    import joblib
    joblib.dump({"scaler": scaler, "columns": list(X_train.columns)},
                MODELS_DIR / "scaler.joblib", compress=3)
    log("wrote results/data_summary.json")
    return summary


if __name__ == "__main__":
    main()
