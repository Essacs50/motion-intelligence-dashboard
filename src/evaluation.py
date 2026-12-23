"""Metrics and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import ACTIVITY_NAMES, FIGURES_DIR

LABELS = list(ACTIVITY_NAMES)
LABEL_NAMES = [ACTIVITY_NAMES[i] for i in LABELS]


def compute_metrics(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    report = classification_report(
        y_true, y_pred, labels=LABELS, target_names=LABEL_NAMES,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall": round(report[name]["recall"], 4),
                "f1": round(report[name]["f1-score"], 4),
                "support": int(report[name]["support"]),
            }
            for name in LABEL_NAMES
        },
    }


def top_confusions(cm: np.ndarray, k: int = 5) -> list[dict]:
    out = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                out.append({
                    "true": LABEL_NAMES[i],
                    "predicted": LABEL_NAMES[j],
                    "count": int(cm[i, j]),
                })
    return sorted(out, key=lambda d: -d["count"])[:k]


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABEL_NAMES)))
    ax.set_yticks(range(len(LABEL_NAMES)))
    ax.set_xticklabels(LABEL_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(LABEL_NAMES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(rows: list[dict], path: Path) -> Path:
    names = [r["model"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    f1 = [r["f1_macro"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - 0.2, acc, 0.4, label="Accuracy")
    ax.bar(x + 0.2, f1, 0.4, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Model comparison on the 9 unseen volunteers")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pca_scatter(Z: np.ndarray, y: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    cmap = plt.get_cmap("tab10")
    for i, label in enumerate(LABELS):
        mask = y == label
        ax.scatter(Z[mask, 0], Z[mask, 1], s=6, alpha=0.6, color=cmap(i),
                   label=ACTIVITY_NAMES[label])
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Training windows projected on the first two principal components")
    ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_elbow(rows: list[dict], path: Path) -> Path:
    ks = [r["k"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(ks, [r["inertia"] for r in rows], marker="o")
    axes[0].set_title("Elbow (inertia)")
    axes[0].set_xlabel("k")
    axes[1].plot(ks, [r["silhouette"] for r in rows], marker="o", color="darkorange")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_clusters(Z: np.ndarray, labels: np.ndarray, path: Path,
                  title: str = "K-means clusters (PCA projection)") -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    cmap = plt.get_cmap("tab10")
    for c in np.unique(labels):
        mask = labels == c
        ax.scatter(Z[mask, 0], Z[mask, 1], s=6, alpha=0.6, color=cmap(int(c) % 10),
                   label=("noise (-1)" if c == -1 else f"cluster {c}"))
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(title)
    ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_custom_feature_distributions(features, y, path: Path) -> Path:
    import pandas as pd

    df = pd.DataFrame(features)
    df["activity"] = [ACTIVITY_NAMES[i] for i in y]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col in zip(axes, [c for c in df.columns if c != "activity"]):
        data = [df.loc[df.activity == name, col].values for name in LABEL_NAMES]
        ax.boxplot(data, labels=[n.replace("WALKING_", "W_") for n in LABEL_NAMES],
                   showfliers=False)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_json(obj, path: Path) -> Path:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def plot_reduction_comparison(rows: list[dict], path: Path) -> Path:
    """Cross-validated F1 for KNN and SVM under each reduction setting."""
    algos = sorted({r["algorithm"] for r in rows})
    settings = []
    for r in rows:
        if r["reduction"] not in settings:
            settings.append(r["reduction"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    width = 0.8 / max(len(algos), 1)
    for i, algo in enumerate(algos):
        vals = [next((r["cv_f1_macro"] for r in rows
                      if r["algorithm"] == algo and r["reduction"] == s), 0) for s in settings]
        xs = np.arange(len(settings)) + i * width
        ax.bar(xs, vals, width, label=algo)
    ax.set_xticks(np.arange(len(settings)) + width * (len(algos) - 1) / 2)
    ax.set_xticklabels([s.replace(":", " = ") for s in settings], fontsize=8)
    ax.set_ylabel("CV macro F1")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Dimensionality reduction: grouped 5-fold CV")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_importance(importance: list[dict], custom: list[str], path: Path) -> Path:
    """Top Random-Forest features; the team's own features are highlighted."""
    rows = importance[:20][::-1]
    labels = [r["feature"] for r in rows]
    values = [r["importance"] for r in rows]
    colors = ["#d9534f" if any(c.replace("_", " ") in lab or c in lab for c in custom)
              else "#5b8db8" for lab in labels]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(labels, values, color=colors)
    ax.set_xlabel("Random Forest importance")
    ax.set_title("Top 20 features (red = team-designed features)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_balance(y_train, y_test, path: Path) -> Path:
    """Windows per activity, training vs test split."""
    names = [ACTIVITY_NAMES[i] for i in LABELS]
    tr = [int(np.sum(y_train == i)) for i in LABELS]
    te = [int(np.sum(y_test == i)) for i in LABELS]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(x - 0.2, tr, 0.4, label="train (21 volunteers)")
    ax.bar(x + 0.2, te, 0.4, label="test (9 volunteers)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("windows")
    ax.set_title("UCI HAR: windows per activity in each split")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_raw_window(raw: np.ndarray, y: np.ndarray, path: Path) -> Path:
    """One 2.56 s window of walking vs one of sitting, 3 acceleration axes."""
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.4), sharex=True)
    for ax, activity, title in ((axes[0], 1, "WALKING"), (axes[1], 4, "SITTING")):
        idx = int(np.where(y == activity)[0][0])
        window = raw[idx]
        for c, axis_name in zip((6, 7, 8), ("x", "y", "z")):
            ax.plot(window[:, c], label=f"total_acc_{axis_name}", linewidth=1)
        ax.set_title(f"{title} - one window (128 samples = 2.56 s)", fontsize=9)
        ax.set_ylabel("g")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=3)
    axes[1].set_xlabel("sample (50 Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_scaling_effect(raw_values, train_scaled, test_scaled, feature_name: str, path: Path) -> Path:
    """Before / after standardisation for one feature."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    axes[0].hist(raw_values, bins=60, alpha=0.85, color="#5b8db8")
    axes[0].set_title(f"before: {feature_name} (raw)", fontsize=9)
    axes[0].set_xlabel("raw value")
    axes[1].hist(train_scaled, bins=60, alpha=0.7, label="train", color="#5b8db8")
    axes[1].hist(test_scaled, bins=60, alpha=0.5, label="test", color="#d9534f")
    axes[1].set_title("after: z-score with TRAIN mean/std", fontsize=9)
    axes[1].set_xlabel("standardised value")
    axes[1].set_xlim(-5, 5)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_hyperparameter_curve(rows: list[dict], x_key: str, y_key: str, path: Path,
                              xlabel: str = "", title: str = "") -> Path:
    """Cross-validated score against one hyper-parameter."""
    xs = [r[x_key] for r in rows]
    ys = [r[y_key] for r in rows]
    errs = [r.get(f"{y_key}_std", 0) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, color="#5b8db8")
    ax.set_xlabel(xlabel or x_key)
    ax.set_ylabel("grouped 5-fold CV macro F1")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
