"""Motion Intelligence - interactive dashboard (Streamlit).

    streamlit run app.py

Three pages, as the course asks for:
  Data    - what the dataset contains: sample rows, class balance, one chart.
  Models  - pick KNN, SVM or K-means, set its parameters, see metrics and the
            confusion matrix on the 9 volunteers the model never trained on.
  Predict - load a window (or type values) and get the activity with its
            probability, plus the cluster it falls into.

Every model shown here is fitted on the 21 training volunteers only; the test
volunteers are used for scoring and for the example windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.clustering import build_pipeline as build_kmeans
from src.config import ACTIVITY_NAMES, ACTIVITY_NAMES_AR
from src.custom_features import build_custom_features
from src.data_loader import load_dataset
from src.evaluation import compute_metrics
from src.models import build_pipeline

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Motion Intelligence", page_icon="🏃", layout="wide")


@st.cache_data(show_spinner="Loading UCI HAR ...")
def get_data():
    train, test = load_dataset(with_raw=True)
    team_train = build_custom_features(train.raw)
    team_test = build_custom_features(test.raw)
    return train, test, team_train, team_test


@st.cache_resource(show_spinner="Fitting K-means ...")
def get_kmeans(k: int):
    train, test, _, _ = get_data()
    return build_kmeans(k, n_init=10).fit(train.X)


@st.cache_resource(show_spinner="Training the model ...")
def get_model(algorithm: str, params: tuple, with_team_features: bool):
    train, test, team_train, team_test = get_data()
    kwargs = dict(params)
    X = train.X if not with_team_features else pd.concat(
        [train.X.reset_index(drop=True), team_train], axis=1)
    Xt = test.X if not with_team_features else pd.concat(
        [test.X.reset_index(drop=True), team_test], axis=1)
    if algorithm == "svm":
        kwargs["probability"] = True
    pipe = build_pipeline(algorithm, **kwargs).fit(X, y=train.y)
    y_pred = pipe.predict(Xt)
    return pipe, compute_metrics(test.y, y_pred), X.columns.tolist()


def confusion_figure(cm, title):
    labels = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=6,
                    color="white" if value > np.max(cm) / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- pages
def page_data():
    train, test, team_train, _ = get_data()
    st.header("Data")
    st.caption("UCI HAR - smartphone accelerometer and gyroscope, 6 activities, "
               "30 volunteers. The split is by volunteer, never random.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training windows", f"{len(train):,}", help="21 volunteers")
    c2.metric("Test windows", f"{len(test):,}", help="9 different volunteers")
    c3.metric("Features", f"{train.X.shape[1]}", help="the published 561 UCI HAR features")
    c4.metric("Team features", f"{team_train.shape[1]}", help="designed by us, from the raw signals")

    st.subheader("Sample rows")
    view = train.X.head(8).iloc[:, :8].copy()
    view.index.name = "window"
    st.dataframe(view, use_container_width=True)
    st.caption(f"Showing 8 of {train.X.shape[1]} features for the first 8 windows.")

    left, right = st.columns(2)
    with left:
        st.subheader("Class balance")
        counts = pd.DataFrame({
            "train": pd.Series(train.y).value_counts().sort_index(),
            "test": pd.Series(test.y).value_counts().sort_index(),
        })
        counts.index = [ACTIVITY_NAMES[i] for i in counts.index]
        st.bar_chart(counts)
    with right:
        st.subheader("One chart: our Jerk Index")
        df = pd.DataFrame({"jerk_index": team_train.jerk_index,
                           "activity": [ACTIVITY_NAMES[i] for i in train.y]})
        st.bar_chart(df.groupby("activity").jerk_index.mean().sort_values())
        st.caption("Mean jerk per activity. Moving activities sit around 0.09, the three "
                   "static ones around 0.003: a 31x gap, computed by us from the raw signals.")


def page_models():
    st.header("Models")
    kind = st.selectbox("Algorithm", ["KNN", "SVM (RBF)", "K-means"], index=0)
    with_team = st.checkbox("Include the two team features", value=False)

    if kind == "K-means":
        k = st.slider("k (clusters)", 2, 10, 6)
        if st.button("Run K-means", type="primary"):
            km = get_kmeans(k)
            train, test, _, _ = get_data()
            labels = km.predict(test.X)
            st.write(f"Silhouette on the test volunteers: "
                     f"{__import__('sklearn.metrics', fromlist=['x']).silhouette_score(test.X, labels):.4f}")
            table = pd.DataFrame({"cluster": labels, "activity": [ACTIVITY_NAMES[i] for i in test.y]})
            st.dataframe(pd.crosstab(table.cluster, table.activity), use_container_width=True)
        return

    if kind == "KNN":
        k = st.slider("k (neighbours)", 1, 31, 21, step=2)
        weights = st.selectbox("Weights", ["distance", "uniform"])
        p = st.radio("Distance", [1, 2], horizontal=True,
                     format_func=lambda v: "Manhattan (p=1)" if v == 1 else "Euclidean (p=2)")
        params = (("n_neighbors", k), ("weights", weights), ("p", p))
    else:
        C = st.select_slider("C (regularisation)", [0.1, 1, 10, 100], value=1)
        gamma = st.selectbox("gamma", ["scale", 0.01])
        params = (("C", C), ("gamma", gamma))

    if st.button("Train and evaluate", type="primary"):
        pipe, metrics, columns = get_model(
            "knn" if kind == "KNN" else "svm", params, with_team)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m2.metric("Macro F1", f"{metrics['f1_macro']:.3f}")
        m3.metric("Macro precision", f"{metrics['precision_macro']:.3f}")
        m4.metric("Macro recall", f"{metrics['recall_macro']:.3f}")
        st.caption("Measured on the 9 test volunteers, who are not in the training set.")
        st.pyplot(confusion_figure(metrics["confusion_matrix"], f"{kind} - confusion matrix"))
        st.dataframe(pd.DataFrame(metrics["per_class"]).T, use_container_width=True)
        st.session_state["model"] = pipe
        st.session_state["columns"] = columns
        st.session_state["model_name"] = kind


def page_predict():
    st.header("Predict")
    st.caption("Pick a window from the test volunteers, or paste your own feature values.")

    train, test, _, team_test = get_data()
    source = st.radio("Input", ["Load a window from the test set", "Enter values manually",
                                "Upload a CSV of windows"],
                      horizontal=True)

    if source == "Upload a CSV of windows":
        model = st.session_state.get("model")
        if model is None:
            st.info("Train a model on the Models page first, then come back here.")
            return
        up = st.file_uploader(
            "CSV of windows: one window per row, the 561 published feature columns "
            "(a column named true_activity is optional)", type=["csv"])
        if up is None:
            st.caption("The header row is optional. Columns must be the 561 published "
                       "features in the same order as the training data.")
            return
        frame = pd.read_csv(up)
        truth = None
        if "true_activity" in frame.columns:
            truth = frame.pop("true_activity")
        if list(frame.columns) == list(train.X.columns):
            X_new = frame
        elif frame.shape[1] == len(train.X.columns):
            X_new = frame.set_axis(train.X.columns, axis=1)
        else:
            st.error(f"Expected {len(train.X.columns)} feature columns, got {frame.shape[1]}.")
            return
        proba = model.predict_proba(X_new)
        pred = model.classes_[proba.argmax(axis=1)]
        clusters = get_kmeans(6).predict(X_new)
        out = pd.DataFrame({
            "row": range(1, len(X_new) + 1),
            "predicted activity": [ACTIVITY_NAMES[int(p)] for p in pred],
            "arabic": [ACTIVITY_NAMES_AR[ACTIVITY_NAMES[int(p)]] for p in pred],
            "probability": proba.max(axis=1).round(3),
            "cluster": clusters,
        })
        if truth is not None:
            out.insert(1, "true activity", truth.to_numpy())
            out["correct"] = out["true activity"].to_numpy() == out["predicted activity"].to_numpy()
        st.dataframe(out, use_container_width=True)
        if truth is not None:
            st.write(f"Correct: {int(out['correct'].sum())} of {len(out)}")
        return

    if source == "Load a window from the test set":
        idx = st.number_input("Window index", 0, len(test) - 1, 0, step=1)
        row = test.X.iloc[[int(idx)]]
        st.write(f"True activity of this window: **{ACTIVITY_NAMES[int(test.y[int(idx)])]}**")
    else:
        st.write("Paste a comma-separated row of 561 values (the order of the cleaned features):")
        text = st.text_area("values", height=90)
        if not text.strip():
            st.stop()
        values = [float(v) for v in text.replace("\n", ",").split(",") if v.strip()]
        if len(values) != train.X.shape[1]:
            st.error(f"Expected {train.X.shape[1]} values, got {len(values)}.")
            st.stop()
        row = pd.DataFrame([values], columns=train.X.columns)

    model = st.session_state.get("model")
    if model is None:
        st.info("Train a model on the Models page first, then come back here.")
        return

    with_team = st.checkbox("Use the two team features (must match how the model was trained)",
                            value=False)
    if with_team:
        st.warning("The two team features come from the raw signal window, so they are only "
                   "available for windows loaded from the dataset, not for typed values.")

    features = row if not (with_team and source.startswith("Load")) else pd.concat(
        [row.reset_index(drop=True), team_test.iloc[[int(idx)]].reset_index(drop=True)], axis=1)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        pred = model.classes_[int(np.argmax(proba))]
        st.subheader(f"Prediction: {ACTIVITY_NAMES[int(pred)]} "
                     f"({ACTIVITY_NAMES_AR[ACTIVITY_NAMES[int(pred)]]})")
        st.write(f"Confidence: **{proba.max():.1%}**")
        table = pd.DataFrame({"activity": [ACTIVITY_NAMES[int(c)] for c in model.classes_],
                              "probability": proba}).set_index("activity")
        st.bar_chart(table)

    km = get_kmeans(6)
    cluster = int(km.predict(features)[0])
    st.subheader(f"Cluster: {cluster}")
    labels = km.predict(test.X)
    share = pd.Series([ACTIVITY_NAMES[i] for i in test.y[labels == cluster]]).value_counts(normalize=True)
    st.write("This cluster is mostly: " + ", ".join(
        f"{name} ({p:.0%})" for name, p in share.head(3).items()))


# --------------------------------------------------------------------- main
st.sidebar.title("Motion Intelligence")
st.sidebar.caption("Pattern Recognition - Pattern Pulse")
page = st.sidebar.radio("Page", ["Data", "Models", "Predict"])
st.sidebar.divider()
st.sidebar.caption("Educational project. Public dataset (UCI HAR); no personal or medical data.")

{"Data": page_data, "Models": page_models, "Predict": page_predict}[page]()
