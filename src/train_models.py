"""Step 2: KNN and SVM, tuned and evaluated honestly.

    python -m src.train_models --stage scan-knn,tune-knn
    python -m src.train_models --stage scan-svm,tune-svm
    python -m src.train_models --stage final,pca

Every number comes from one of two places, and the report keeps them apart:

* cross-validation, grouped by volunteer, on the 21 training volunteers only;
* the test set, 9 volunteers the model has never seen, touched once per model.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np

from . import evaluation as ev
from .config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from .data_loader import load_dataset
from .models import MODELS, build_pipeline, cv_scores, grid_search


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def data():
    train, test = load_dataset(with_raw=False)
    return train.X, train.y, train.subjects, test.X, test.y


def save(name: str, payload) -> None:
    ev.save_json(payload, RESULTS_DIR / f"{name}.json")


def load(name: str):
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------- KNN stages
def scan_knn() -> dict:
    X, y, groups, _, _ = data()
    rows = []
    for k in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25):
        pipe = build_pipeline("knn", n_neighbors=k, weights="distance", p=2)
        scores = cv_scores(pipe, X, y, groups)
        rows.append({"k": k, "f1_macro": scores["f1_macro"],
                     "f1_macro_std": scores["f1_macro_std"],
                     "accuracy": scores["accuracy"]})
        log(f"  k={k}: CV f1={scores['f1_macro']:.4f} (+-{scores['f1_macro_std']:.4f})")
    payload = {"scan": rows}
    save("step2_knn_scan", payload)
    ev.plot_hyperparameter_curve(rows, "k", "f1_macro", FIGURES_DIR / "knn_k_curve.png",
                                 xlabel="k (number of neighbours)",
                                 title="KNN: effect of k (grouped 5-fold CV, distance weights)")
    return payload


def manual_search(algorithm: str, grid: dict, X, y, groups) -> dict:
    """Small explicit grid search on grouped CV.

    A plain loop instead of GridSearchCV: same folds, same scoring, but no
    joblib copies of the feature matrix, which matters on a 1 GB laptop.
    """
    from itertools import product

    keys = list(grid)
    best, best_score, trials = None, -1.0, []
    for values in product(*grid.values()):
        params = dict(zip(keys, values))
        kwargs = {k.split("__", 1)[1]: v for k, v in params.items()}
        scores = cv_scores(build_pipeline(algorithm, **kwargs), X, y, groups)
        trials.append({"params": {k: str(v) for k, v in params.items()},
                       "cv_f1_macro": scores["f1_macro"]})
        log(f"    {kwargs}: CV f1={scores['f1_macro']:.4f}")
        if scores["f1_macro"] > best_score:
            best, best_score = params, scores["f1_macro"]
    return {"best_params": {k: str(v) for k, v in best.items()},
            "cv_f1_macro": round(float(best_score), 4), "trials": trials}


def tune_knn() -> dict:
    X, y, groups, _, _ = data()
    grid = {"clf__n_neighbors": [5, 7, 9, 11, 15, 21],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2]}
    payload = manual_search("knn", grid, X, y, groups)
    log(f"  best KNN: {payload['best_params']} CV f1={payload['cv_f1_macro']}")
    save("step2_knn_tuned", payload)
    return payload


# --------------------------------------------------------------- SVM stages
def scan_svm() -> dict:
    X, y, groups, _, _ = data()
    rows = []
    for C in (0.1, 1, 10, 100):
        pipe = build_pipeline("svm", C=C, gamma="scale")
        scores = cv_scores(pipe, X, y, groups)
        rows.append({"C": C, "f1_macro": scores["f1_macro"],
                     "f1_macro_std": scores["f1_macro_std"],
                     "accuracy": scores["accuracy"]})
        log(f"  C={C}: CV f1={scores['f1_macro']:.4f} (+-{scores['f1_macro_std']:.4f})")
    payload = {"scan": rows}
    save("step2_svm_scan", payload)
    ev.plot_hyperparameter_curve(rows, "C", "f1_macro", FIGURES_DIR / "svm_c_curve.png",
                                 xlabel="C (regularisation)",
                                 title="SVM (RBF): effect of C (grouped 5-fold CV)")
    return payload


def tune_svm() -> dict:
    X, y, groups, _, _ = data()
    grid = {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]}
    payload = manual_search("svm", grid, X, y, groups)
    log(f"  best SVM: {payload['best_params']} CV f1={payload['cv_f1_macro']}")
    save("step2_svm_tuned", payload)
    return payload


# ------------------------------------------------------------- final numbers
def _params(d: dict) -> dict:
    out = {}
    for key, value in d.items():
        short = key.split("__", 1)[1] if "__" in key else key
        try:
            out[short] = int(value)
        except (TypeError, ValueError):
            try:
                out[short] = float(value)
            except (TypeError, ValueError):
                out[short] = value
    return out


def final() -> dict:
    X, y, groups, Xt, yt = data()
    knn_tuned = load("step2_knn_tuned")
    svm_tuned = load("step2_svm_tuned")
    if not knn_tuned or not svm_tuned:
        raise RuntimeError("run the tuning stages first")

    result = {"data": {"train_windows": int(len(y)), "test_windows": int(len(yt)),
                       "train_subjects": int(len(set(groups.tolist())))},
              "models": {}}
    rows = []
    for key, tuned in (("knn", knn_tuned), ("svm", svm_tuned)):
        params = _params(tuned["best_params"])
        display = MODELS[key][1]
        log(f"final {display} with {params}")

        cv = cv_scores(build_pipeline(key, **params), X, y, groups)
        log(f"  CV: acc={cv['accuracy']:.4f} f1={cv['f1_macro']:.4f}")

        kwargs = {**params, "probability": True} if key == "svm" else params
        t0 = time.time()
        model = build_pipeline(key, **kwargs).fit(X, y)
        fit_seconds = round(time.time() - t0, 1)
        y_pred = model.predict(Xt)
        metrics = ev.compute_metrics(yt, y_pred)
        metrics["confusion_pairs"] = ev.top_confusions(np.array(metrics["confusion_matrix"]))
        log(f"  TEST: acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f} "
            f"({fit_seconds}s to fit)")
        joblib.dump(model, MODELS_DIR / f"{key}_pipeline.joblib", compress=3)
        ev.plot_confusion(np.array(metrics["confusion_matrix"]),
                          f"{display} - test set (9 unseen volunteers)",
                          FIGURES_DIR / f"confusion_{key}.png")

        result["models"][key] = {
            "name": display,
            "best_params": params,
            "cv": cv,
            "test": {k: v for k, v in metrics.items() if k != "per_class"},
            "per_class": metrics["per_class"],
            "fit_seconds": fit_seconds,
        }
        rows.append({"model": display, "accuracy": metrics["accuracy"],
                     "f1_macro": metrics["f1_macro"]})

    ev.plot_model_comparison(rows, FIGURES_DIR / "model_comparison.png")
    save("metrics_knn_svm", result)
    return result


def pca_compare() -> dict:
    """The same two models with and without PCA(60) in front."""
    X, y, groups, Xt, yt = data()
    tuned = {"knn": _params(load("step2_knn_tuned")["best_params"]),
             "svm": _params(load("step2_svm_tuned")["best_params"])}
    rows = []
    for key in ("knn", "svm"):
        for label, reduction in (("none", ("none", None)), ("pca", ("pca", 60))):
            pipe = build_pipeline(key, reduction=reduction, **tuned[key])
            cv = cv_scores(pipe, X, y, groups)
            test_f1 = ev.compute_metrics(yt, pipe.fit(X, y).predict(Xt))["f1_macro"]
            rows.append({"model": MODELS[key][1], "setting": label,
                         "cv_f1_macro": cv["f1_macro"],
                         "cv_f1_macro_std": cv["f1_macro_std"],
                         "test_f1_macro": round(test_f1, 4),
                         "fit_seconds": cv["fit_seconds_total"]})
            log(f"  {key} [{label}]: CV f1={cv['f1_macro']:.4f} test f1={test_f1:.4f} "
                f"({cv['fit_seconds_total']}s)")
    payload = {"rows": rows}
    save("step2_pca_compare", payload)
    ev.plot_reduction_comparison(
        [{"algorithm": r["model"], "reduction": r["setting"], "cv_f1_macro": r["cv_f1_macro"]}
         for r in rows],
        FIGURES_DIR / "pca_comparison.png")
    return payload


STAGES = {"scan-knn": scan_knn, "tune-knn": tune_knn, "scan-svm": scan_svm,
          "tune-svm": tune_svm, "final": final, "pca": pca_compare}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    names = list(STAGES) if args.stage == "all" else [s.strip() for s in args.stage.split(",")]
    for name in names:
        log(f"===== {name} =====")
        STAGES[name]()
