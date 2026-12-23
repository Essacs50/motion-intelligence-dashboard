"""Motion Intelligence - interactive dashboard (Streamlit).

    streamlit run app.py

Three pages, as the course asks for:
  Data    - what the dataset contains: headline numbers, sample rows, class balance,
            and the team's Jerk Index feature.
  Models  - pick KNN, SVM or K-means, set its parameters, see the metrics and the
            confusion matrix on the 9 volunteers the model never trained on.
  Predict - load a window, type values, or upload a CSV of windows, and get the
            activity with its probability plus the cluster it falls into.

Every model shown here is fitted on the 21 training volunteers only; the test
volunteers are used for scoring and for the example windows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.clustering import build_pipeline as build_kmeans
from src.config import ACTIVITY_NAMES, ACTIVITY_NAMES_AR
from src.custom_features import build_custom_features
from src.data_loader import load_dataset
from src.evaluation import compute_metrics
from src.models import build_pipeline

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# ----------------------------------------------------------------- palette (light)
ACCENT = "#4F46E5"
ACCENT_SOFT = "#EEF2FF"
INK = "#101828"
MUTED = "#667085"
LINE = "#E4E7EC"
CARD = "#FFFFFF"
GOOD = "#12B76A"
BAD = "#F04438"
GRID = "#EDF0F5"
SERIES = ["#4F46E5", "#0EA5E9", "#12B76A", "#F79009", "#7A5AF8", "#F04438"]

st.set_page_config(page_title="Motion Intelligence", page_icon="🏃", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------- style
st.markdown(
    """
    <style>
    html, body, .stApp { background: #F7F8FC; color: #101828; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
    h1, h2, h3, h4 { letter-spacing: -0.01em; color: #101828; }
    p, span, label, li { color: #101828; }

    .hero { margin: 0 0 1.3rem 0; }
    .hero h1 { font-size: 2.1rem; margin: 0 0 .3rem 0; font-weight: 700; }
    .hero p { color: #667085; margin: 0; font-size: .98rem; line-height: 1.5; max-width: 760px; }

    /* KPI cards */
    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 14px; margin: 0 0 1.2rem 0; }
    .kpi { background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px;
           padding: 16px 18px; box-shadow: 0 1px 3px rgba(16,24,40,.06); }
    .kpi .label { color: #667085; font-size: .76rem; letter-spacing: .07em;
                  text-transform: uppercase; font-weight: 600; margin-bottom: .4rem; }
    .kpi .value { font-size: 1.85rem; font-weight: 700; line-height: 1.15; color: #101828;
                  font-variant-numeric: tabular-nums; }
    .kpi .sub { color: #667085; font-size: .8rem; margin-top: .35rem; line-height: 1.45; }
    .ar { direction: rtl; unicode-bidi: isolate; display: inline-block; }

    /* generic card */
    .card { background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 16px;
            padding: 16px 18px; box-shadow: 0 1px 3px rgba(16,24,40,.06); margin-bottom: 12px; }
    .card h4 { margin: 0 0 .2rem 0; font-size: 1.02rem; }
    .card p.sub { color: #667085; margin: 0 0 .5rem 0; font-size: .85rem; line-height: 1.5; }

    .row-card { background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 14px;
                padding: 12px 14px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(16,24,40,.05); }
    .row-card .name { font-weight: 700; font-size: 1.02rem; }
    .row-card .meta { color: #667085; font-size: .82rem; }

    .pill { display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: .74rem; font-weight: 700; }
    .pill.ok { background: #ECFDF3; color: #027A48; border: 1px solid #ABEFC6; }
    .pill.no { background: #FEF3F2; color: #B42318; border: 1px solid #FECDCA; }

    .callout { background: #FFFAEB; border: 1px solid #FEDF89; border-radius: 12px;
               padding: 12px 14px; font-size: .88rem; color: #7A2E0E; margin: .4rem 0 1rem 0; }

    /* tabs as a pill switch (Streamlit 1.5x: role=tablist + data-testid=stTab) */
    div[role="tablist"], .stTabs [data-baseweb="tab-list"] {
        gap: 4px; background: #EFF1F7; padding: 5px; border-radius: 999px;
        width: fit-content; border: 0 !important; }
    div[role="tablist"]::after, .react-aria-SelectionIndicator,
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] { display: none !important; }
    [data-testid="stTab"], .stTabs [data-baseweb="tab"] {
        border-radius: 999px !important; padding: 8px 22px !important; height: auto;
        background: transparent; border: 0 !important; }
    [data-testid="stTab"] p, .stTabs [data-baseweb="tab"] p {
        color: #667085; font-weight: 600; font-size: .95rem; }
    [data-testid="stTab"][aria-selected="true"], .stTabs [aria-selected="true"] {
        background: #FFFFFF !important; box-shadow: 0 1px 3px rgba(16,24,40,.14); }
    [data-testid="stTab"][aria-selected="true"] p, .stTabs [aria-selected="true"] p {
        color: #4F46E5 !important; }
    div[role="tabpanel"] { padding-top: 1.2rem; }

    /* widgets */
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden;
        border: 1px solid #E4E7EC; }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
    div[data-testid="stExpander"] { border-radius: 12px; border: 1px solid #E4E7EC; background: #FFFFFF; }
    .stAlert { border-radius: 12px; }
    div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input,
    textarea { border-radius: 10px !important; }
    div[data-testid="stFileUploader"] { background: #FFFFFF; border-radius: 12px;
        border: 1px dashed #CBD5E1; padding: 6px; }
    section[data-testid="stSidebar"] { display: none; }

    @media (max-width: 760px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .hero h1 { font-size: 1.6rem; }
      .kpi .value { font-size: 1.45rem; }
      .block-container { padding-left: 1rem; padding-right: 1rem; }
      .stTabs [data-baseweb="tab"] { padding: 7px 14px; }
      .stTabs [data-baseweb="tab-list"] { width: 100%; justify-content: space-between; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def kpi_grid(items: list[tuple[str, str, str]]) -> None:
    cards = ""
    for label, value, sub in items:
        plain = len(str(value).replace("<", " ").split(">")[-1].strip())
        size = ' style="font-size:1.28rem; line-height:1.3"' if plain > 11 else ""
        cards += (f'<div class="kpi"><div class="label">{label}</div>'
                  f'<div class="value"{size}>{value}</div>'
                  f'<div class="sub">{sub}</div></div>')
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def card_head(title: str, subtitle: str = "") -> None:
    sub = f'<p class="sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="card"><h4>{title}</h4>{sub}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def style_fig(fig, height: int = 330):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK, bordercolor=LINE),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    return fig


# ----------------------------------------------------------------- data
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
    z = np.array(cm)
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        colorscale=[[0.0, "#F5F7FF"], [1.0, "#4F46E5"]], showscale=False,
        xgap=3, ygap=3,
        hovertemplate="true %{y}<br>predicted %{x}<br>%{z} windows<extra></extra>",
    ))
    top = z.max() if z.size else 1
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            fig.add_annotation(x=labels[j], y=labels[i], text=str(int(v)),
                               showarrow=False, font=dict(
                                   color="#FFFFFF" if v / top > 0.55 else INK,
                                   size=12, family="Inter, sans-serif"))
    fig.update_layout(title=title)
    fig.update_yaxes(title="True activity", autorange="reversed")
    fig.update_xaxes(title="Predicted activity", tickangle=-30)
    return style_fig(fig, height=400)


# ----------------------------------------------------------------- pages
def page_data():
    train, test, team_train, _ = get_data()
    kpi_grid([
        ("Training windows", f"{len(train):,}", "21 volunteers"),
        ("Test windows", f"{len(test):,}", "9 different volunteers"),
        ("Features", f"{train.X.shape[1]}", "published UCI HAR features"),
        ("Team features", f"{team_train.shape[1]}", "designed by us, from raw signals"),
    ])

    card_head("What the data is",
              "UCI HAR, smartphone accelerometer and gyroscope, six activities, 30 volunteers. "
              "The split is by volunteer, never random, so the model is always judged on people "
              "it has never seen. A row is a 2.56 second window (128 readings at 50 Hz), not a "
              "single reading.")

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Windows per activity**")
            st.caption("The split is by volunteer: 21 train, 9 test, no overlap.")
            counts = pd.DataFrame({
                "train": pd.Series(train.y).value_counts().sort_index(),
                "test": pd.Series(test.y).value_counts().sort_index(),
            })
            counts.index = [ACTIVITY_NAMES[i] for i in counts.index]
            fig = go.Figure()
            fig.add_bar(x=counts.index, y=counts["train"], name="train",
                        marker_color=ACCENT, hovertemplate="%{x}<br>train %{y}<extra></extra>")
            fig.add_bar(x=counts.index, y=counts["test"], name="test",
                        marker_color="#0EA5E9", hovertemplate="%{x}<br>test %{y}<extra></extra>")
            fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig.update_xaxes(tickangle=-30)
            st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})

    with right:
        with st.container(border=True):
            st.markdown("**Jerk Index, our own feature**")
            st.caption("Mean jerk per activity. Moving activities sit around 0.09, the three static "
                       "ones around 0.003: a 31x gap, computed by us from the raw signals.")
            df = pd.DataFrame({"jerk_index": team_train.jerk_index,
                               "activity": [ACTIVITY_NAMES[i] for i in train.y]})
            means = df.groupby("activity").jerk_index.mean().sort_values()
            colors = [ACCENT if v > 0.01 else "#F79009" for v in means.values]
            fig = go.Figure(go.Bar(x=means.values, y=means.index, orientation="h",
                                   marker_color=colors,
                                   hovertemplate="%{y}<br>mean jerk %{x:.4f}<extra></extra>"))
            fig.update_xaxes(title="mean Jerk Index")
            st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown("**Sample rows**")
        st.caption(f"Showing 8 of {train.X.shape[1]} features for the first 8 training windows.")
        view = train.X.head(8).iloc[:, :8].copy()
        view.index.name = "window"
        st.dataframe(view, use_container_width=True, height=290)


def page_models():
    with st.container(border=True):
        if hasattr(st, "segmented_control"):
            kind = st.segmented_control("Algorithm", ["KNN", "SVM (RBF)", "K-means"],
                                        default="KNN", selection_mode="single")
            kind = kind or "KNN"
        else:
            kind = st.radio("Algorithm", ["KNN", "SVM (RBF)", "K-means"], horizontal=True)

        with_team = st.toggle("Include the two team features", value=False)

        if kind == "K-means":
            k = st.slider("k (clusters)", 2, 10, 6)
            run = st.button("Run K-means", type="primary")
        elif kind == "KNN":
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                k = st.slider("k (neighbours)", 1, 31, 21, step=2)
            with c2:
                weights = st.selectbox("Weights", ["distance", "uniform"])
            with c3:
                if hasattr(st, "segmented_control"):
                    dist = st.segmented_control("Distance", ["Manhattan (p=1)", "Euclidean (p=2)"],
                                                default="Manhattan (p=1)", selection_mode="single")
                    dist = dist or "Manhattan (p=1)"
                    p = 1 if dist.startswith("Manhattan") else 2
                else:
                    p = st.radio("Distance", [1, 2], horizontal=True,
                                 format_func=lambda v: "Manhattan (p=1)" if v == 1 else "Euclidean (p=2)")
            params = (("n_neighbors", k), ("weights", weights), ("p", p))
            run = st.button("Train and evaluate", type="primary")
        else:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                C = st.select_slider("C (regularisation)", [0.1, 1, 10, 100], value=1)
            with c2:
                gamma = st.selectbox("gamma", ["scale", 0.01])
            params = (("C", C), ("gamma", gamma))
            run = st.button("Train and evaluate", type="primary")

    if kind == "K-means":
        if run:
            km = get_kmeans(k)
            train, test, _, _ = get_data()
            labels = km.predict(test.X)
            sil = silhouette_score(test.X, labels)
            kpi_grid([
                ("k", f"{k}", "clusters"),
                ("Silhouette", f"{sil:.4f}", "on the test volunteers"),
                ("Windows", f"{len(test):,}", "assigned"),
                ("Test volunteers", "9", "never in training"),
            ])
            left, right = st.columns([1.05, 1], gap="medium")
            with left:
                with st.container(border=True):
                    st.markdown("**Cluster against the real activity**")
                    st.caption("K-means never sees the labels; this table is only how well it agrees.")
                    table = pd.DataFrame({"cluster": labels,
                                          "activity": [ACTIVITY_NAMES[i] for i in test.y]})
                    cross = pd.crosstab(table.cluster, table.activity)
                    fig = go.Figure(go.Heatmap(
                        z=cross.values, x=list(cross.columns), y=[f"cluster {c}" for c in cross.index],
                        colorscale=[[0.0, "#F5F7FF"], [1.0, "#4F46E5"]], showscale=False,
                        xgap=3, ygap=3,
                        hovertemplate="%{y}<br>%{x}<br>%{z} windows<extra></extra>"))
                    fig.update_xaxes(tickangle=-30)
                    st.plotly_chart(style_fig(fig, height=360), use_container_width=True,
                                    config={"displayModeBar": False})
            with right:
                with st.container(border=True):
                    st.markdown("**Where the clusters sit**")
                    st.caption("Test windows projected on the first two principal components, coloured by cluster.")
                    xy = PCA(n_components=2, random_state=42).fit_transform(test.X)
                    scat = pd.DataFrame({"PC 1": xy[:, 0], "PC 2": xy[:, 1],
                                         "cluster": [f"cluster {c}" for c in labels]})
                    fig = px.scatter(scat, x="PC 1", y="PC 2", color="cluster",
                                     color_discrete_sequence=SERIES, opacity=0.75)
                    fig.update_traces(marker=dict(size=4, line=dict(width=0)))
                    st.plotly_chart(style_fig(fig, height=360), use_container_width=True,
                                    config={"displayModeBar": False})
        else:
            note("Pick k and press <b>Run K-means</b>. The labels are never shown to the algorithm; "
                 "they are only used afterwards to see how well the clusters line up with the activities.")
        return

    if run:
        pipe, metrics, columns = get_model(
            "knn" if kind == "KNN" else "svm", params, with_team)
        st.session_state["model"] = pipe
        st.session_state["columns"] = columns
        st.session_state["model_name"] = kind
        st.session_state["metrics"] = metrics

    metrics = st.session_state.get("metrics")
    if metrics is None:
        note("Pick the settings and press <b>Train and evaluate</b>. KNN takes seconds; SVM about a minute.")
        return

    kpi_grid([
        ("Accuracy", f"{metrics['accuracy']:.3f}", "on the 9 test volunteers"),
        ("Macro F1", f"{metrics['f1_macro']:.3f}", "all six activities weighted equally"),
        ("Macro precision", f"{metrics['precision_macro']:.3f}", "on the test volunteers"),
        ("Macro recall", f"{metrics['recall_macro']:.3f}", "on the test volunteers"),
    ])

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.plotly_chart(confusion_figure(metrics["confusion_matrix"],
                                             f"{st.session_state.get('model_name', '')} - confusion matrix"),
                            use_container_width=True, config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            st.markdown("**Per activity**")
            st.caption("Precision, recall and F1 for each of the six activities.")
            per = pd.DataFrame(metrics["per_class"]).T
            st.dataframe(per.style.format("{:.3f}"), use_container_width=True, height=330)


def _prediction_cards(out: pd.DataFrame) -> None:
    """One card per window, two per row on desktop and in reading order on mobile."""
    for start in range(0, len(out), 2):
        pair = out.iloc[start:start + 2]
        cols = st.columns(len(pair), gap="medium")
        for (_, row), col in zip(pair.iterrows(), cols):
            ok = row.get("correct")
            pill = ""
            if ok is not None and not pd.isna(ok):
                pill = ('<span class="pill ok">correct</span>' if bool(ok)
                        else '<span class="pill no">missed</span>')
            truth = (f'<div class="meta">true: {row["true activity"]}</div>'
                     if "true activity" in row and not pd.isna(row["true activity"]) else "")
            html = (
                f'<div class="row-card">'
                f'<div class="name">{row["predicted activity"]} {pill}</div>'
                f'<div class="meta">{row["arabic"]} &middot; row {int(row["row"])} &middot; '
                f'probability {row["probability"]:.3f} &middot; cluster {int(row["cluster"])}</div>'
                f'{truth}</div>'
            )
            with col:
                st.markdown(html, unsafe_allow_html=True)


def _styled_results(out: pd.DataFrame):
    """Colour the result column so the table reads at a glance (plain words, no glyphs)."""
    if "result" not in out.columns:
        return out
    def _colour(v):
        if v == "correct":
            return "background-color:#ECFDF3;color:#027A48;font-weight:700"
        if v == "missed":
            return "background-color:#FEF3F2;color:#B42318;font-weight:700"
        return ""
    return out.style.map(_colour, subset=["result"])


def page_predict():
    train, test, _, team_test = get_data()
    options = ["Load a window from the test set", "Enter values manually", "Upload a CSV of windows"]
    if hasattr(st, "segmented_control"):
        source = st.segmented_control("Input", options, default=options[0], selection_mode="single")
        source = source or options[0]
    else:
        source = st.radio("Input", options, horizontal=True)

    if source == "Upload a CSV of windows":
        model = st.session_state.get("model")
        if model is None:
            note("Train a model on the <b>Models</b> tab first, then come back here.")
            return
        up = st.file_uploader(
            "CSV of windows: one window per row, the 561 published feature columns "
            "(a column named true_activity is optional)", type=["csv"])
        if up is None:
            st.caption("The header row is optional. Columns must be the 561 published "
                       "features in the same order as the training data.")
            return
        bar = st.progress(0, text="Reading the file ...")
        frame = pd.read_csv(up)
        truth = None
        if "true_activity" in frame.columns:
            truth = frame.pop("true_activity")
        bar.progress(30, text="Checking the columns ...")
        if list(frame.columns) == list(train.X.columns):
            X_new = frame
        elif frame.shape[1] == len(train.X.columns):
            X_new = frame.set_axis(train.X.columns, axis=1)
        else:
            bar.empty()
            st.error(f"Expected {len(train.X.columns)} feature columns, got {frame.shape[1]}.")
            return
        bar.progress(60, text=f"Scoring {len(X_new)} windows ...")
        proba = model.predict_proba(X_new)
        pred = model.classes_[proba.argmax(axis=1)]
        bar.progress(85, text="Assigning clusters ...")
        clusters = get_kmeans(6).predict(X_new)
        bar.progress(100, text="Done")
        bar.empty()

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

        if truth is not None:
            hit = int(out["correct"].sum())
            kpi_grid([
                ("Windows", f"{len(out)}", "scored from the file"),
                ("Correct", f"{hit} / {len(out)}", "against the true activity"),
                ("Mean confidence", f"{out['probability'].mean():.3f}", "of the predicted class"),
                ("Model", st.session_state.get("model_name", "trained"), "trained in this session"),
            ])
        else:
            kpi_grid([
                ("Windows", f"{len(out)}", "scored from the file"),
                ("Mean confidence", f"{out['probability'].mean():.3f}", "of the predicted class"),
                ("Clusters used", f"{out['cluster'].nunique()}", "out of 6"),
                ("Model", st.session_state.get("model_name", "trained"), "trained in this session"),
            ])

        st.markdown("#### Results")
        _prediction_cards(out)
        with st.container(border=True):
            show = out.copy()
            if "correct" in show.columns:
                show["result"] = np.where(show["correct"].astype(bool), "correct", "missed")
                show = show.drop(columns=["correct"])
            st.dataframe(_styled_results(show).format({"probability": "{:.3f}"}),
                         use_container_width=True, height=260, hide_index=True)
            st.download_button("Download the results (CSV)",
                               data=out.to_csv(index=False).encode("utf-8"),
                               file_name="motion_intelligence_predictions.csv",
                               mime="text/csv")
        return

    if source == "Load a window from the test set":
        idx = st.number_input("Window index (0 to %d)" % (len(test) - 1), 0, len(test) - 1, 0, step=1)
        row = test.X.iloc[[int(idx)]]
        st.caption(f"True activity of this window: **{ACTIVITY_NAMES[int(test.y[int(idx)])]}**")
    else:
        st.caption("Paste one row of 561 numbers, separated by commas or spaces "
                   "(the order of the published features).")
        text = st.text_area("values", height=90, placeholder="0.2886, -0.0203, -0.1329, ...")
        if not text.strip():
            return
        try:
            values = [float(v) for v in text.replace(",", " ").split()]
        except ValueError:
            st.error("Some of the values are not numbers. Paste the row as numbers only.")
            return
        if len(values) != train.X.shape[1]:
            st.error(f"Expected {train.X.shape[1]} values, got {len(values)}.")
            return
        row = pd.DataFrame([values], columns=train.X.columns)

    model = st.session_state.get("model")
    if model is None:
        note("Train a model on the <b>Models</b> tab first, then come back here.")
        return

    with_team = st.toggle("Use the two team features (must match how the model was trained)",
                          value=False)
    if with_team:
        st.caption("The two team features come from the raw signal window, so they are only "
                   "available for windows loaded from the dataset, not for typed values.")

    features = row if not (with_team and source.startswith("Load")) else pd.concat(
        [row.reset_index(drop=True), team_test.iloc[[int(idx)]].reset_index(drop=True)], axis=1)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        pred = model.classes_[int(np.argmax(proba))]
        km = get_kmeans(6)
        cluster = int(km.predict(features)[0])
        labels = km.predict(test.X)
        share = pd.Series([ACTIVITY_NAMES[i] for i in test.y[labels == cluster]]).value_counts(
            normalize=True)

        kpi_grid([
            ("Predicted activity", ACTIVITY_NAMES[int(pred)],
             f'<span class="ar">{ACTIVITY_NAMES_AR[ACTIVITY_NAMES[int(pred)]]}</span>'),
            ("Confidence", f"{proba.max():.1%}", "of the predicted class"),
            ("Cluster", f"{cluster}", "from K-means, no labels used"),
            ("Mostly", share.index[0], f"{share.iloc[0]:.0%} of this cluster"),
        ])

        left, right = st.columns([1.1, 1], gap="medium")
        with left:
            with st.container(border=True):
                st.markdown("**Probability per activity**")
                table = pd.DataFrame({"activity": [ACTIVITY_NAMES[int(c)] for c in model.classes_],
                                      "probability": proba})
                fig = go.Figure(go.Bar(x=table.probability, y=table.activity, orientation="h",
                                       marker_color=[ACCENT if a == ACTIVITY_NAMES[int(pred)]
                                                     else "#CBD5E1" for a in table.activity],
                                       hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
                fig.update_xaxes(range=[0, 1], title="probability")
                st.plotly_chart(style_fig(fig, height=300), use_container_width=True,
                                config={"displayModeBar": False})
        with right:
            with st.container(border=True):
                st.markdown("**This cluster is mostly**")
                st.caption("Composition of the assigned cluster across the test volunteers.")
                fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h",
                                       marker_color=SERIES[:len(share)],
                                       hovertemplate="%{y}<br>%{x:.0%}<extra></extra>"))
                fig.update_xaxes(range=[0, 1], tickformat=".0%")
                st.plotly_chart(style_fig(fig, height=300), use_container_width=True,
                                config={"displayModeBar": False})
    return


# --------------------------------------------------------------------- main
hero("Motion Intelligence",
     "Human activity recognition from smartphone motion sensors - Pattern Recognition (PR-2026), "
     "team Pattern Pulse, Faculty of Computers and Artificial Intelligence.")

tab_data, tab_models, tab_predict = st.tabs(["Data", "Models", "Predict"])
with tab_data:
    page_data()
with tab_models:
    page_models()
with tab_predict:
    page_predict()

st.markdown(
    '<p style="color:#98A2B3;font-size:.78rem;margin-top:2rem;text-align:center;">'
    'Motion Intelligence &middot; Pattern Recognition (PR-2026) &middot; Team Pattern Pulse &middot; '
    'educational project on a public dataset (UCI HAR), no personal or medical data.</p>',
    unsafe_allow_html=True,
)
