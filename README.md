# Motion Intelligence — Human Activity Recognition

Course project for **Pattern Recognition (PR-2026)**, Faculty of Computers and Artificial Intelligence, Minia National University.
Team **Pattern Pulse**. Dataset: [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
(7352 training windows from 21 volunteers, 2947 test windows from 9 different volunteers, 6 activities).

The project recognises six activities from smartphone accelerometer and gyroscope windows: walking,
walking upstairs, walking downstairs, sitting, standing, laying. Everything here was measured, not
estimated; where something did not help, the README says so with the number.

**Headline result:** SVM (RBF) reaches **0.9535** test accuracy and **0.9441** Cohen's kappa on the
9 volunteers the model never saw; KNN reaches 0.9050 and 0.8857.

## Team and ownership

One owner per file. The owner's name is in the notebook title and in its file name.

| Member | Owns |
|---|---|
| Essa Ali | the split decision and notebook 01, final results and report figures (08), the report, `app.py` |
| Hazem Mohamed | data loading, validation and raw signals (02), `src/data_loader.py`, `src/split.py`, `scripts/download_data.py` |
| Hossam Hamada | cleaning and scaling (03), `src/preprocessing.py` |
| Ahmed Al-Sauody (Saudi) | KNN (04), team-designed features (07), `src/knn.py`, `src/custom_features.py` |
| Youssef Sayed | SVM (05), K-means (06), `src/svm.py`, `src/clustering.py`, `src/reduction.py` |
| Mohamed Khozaay | evaluation (09), the shared model pipeline and grouped cross-validation, `src/models.py`, `src/evaluation.py` |

## Repository layout

```
.
├── README.md                  this file
├── requirements.txt
├── app.py                     Streamlit dashboard (Data / Models / Predict)
├── notebooks/                 the nine executed notebooks, in pipeline order
├── src/                       the modular code the notebooks are built from
├── scripts/                   data download, tuning, notebook builders, report build
├── docs/                      run and split guide (Arabic)
├── report/report.pdf          the written report (3 pages)
├── results/                   every number as JSON + the figures
├── models/                    preprocessing metadata (the fitted scaler is rebuilt, not committed)
└── data/                      not committed: see data/README.md
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py          # 61 MB, once; see data/README.md
python -m src.train                      # writes results/data_summary.json + figures
streamlit run app.py                     # the dashboard
```

Full pipeline from the command line:

```bash
python -m src.train_models --stage scan-knn,tune-knn
python -m src.train_models --stage final      # grouped CV + one test evaluation
python -m src.train_models --stage pca
python -m src.train_kmeans
```

## Notebooks

Each notebook is self-contained: it downloads the data if needed, rebuilds the split itself and runs
from a fresh Colab session with no imports from `src/`. All nine are committed **executed, with their
outputs saved**, so reading one shows the tables and figures without running anything.

| # | File | Owner | What it shows |
|---|---|---|---|
| 01 | `01_essa_split_and_distribution.ipynb` | Essa Ali | the volunteer-disjoint split, class balance, and KNN / SVM / K-means compared on that same split |
| 02 | `02_hazem_loading_and_raw_signals.ipynb` | Hazem Mohamed | how the data loads and is validated, the raw 128-sample signals |
| 03 | `03_hossam_cleaning_and_scaling.ipynb` | Hossam Hamada | duplicate columns, outliers, winsorising, scaling fitted on training only |
| 04 | `04_saudi_knn.ipynb` | Ahmed Al-Sauody (Saudi) | KNN: the k curve, distance metric, grouped CV, test evaluation |
| 05 | `05_youssef_svm.ipynb` | Youssef Sayed | SVM: the C curve, RBF kernel, grouped CV, test evaluation |
| 06 | `06_youssef_kmeans.ipynb` | Youssef Sayed | K-means: elbow and silhouette to choose k, ARI and NMI against the true activities |
| 07 | `07_saudi_team_features.ipynb` | Ahmed Al-Sauody (Saudi) | the two team-designed features and their measured effect |
| 08 | `08_essa_results_and_figures.ipynb` | Essa Ali | the final results table and every figure used in the report |
| 09 | `09_khozaay_evaluation.ipynb` | Mohamed Khozaay | confusion matrices, per-class precision/recall/F1, Cohen's kappa, fold stability |

## Results

| Model | Settings (chosen by grouped CV) | CV macro F1 | Test accuracy | Test macro F1 | Kappa |
|---|---|---|---|---|---|
| KNN | k = 21, distance weights, Manhattan (p=1) | 0.8971 | 0.9050 | 0.9007 | 0.8857 |
| SVM (RBF) | C = 1, gamma = scale | 0.9324 | 0.9535 | 0.9525 | 0.9441 |
| K-means | k = 6 | silhouette 0.1207, ARI 0.4574, NMI 0.5978 | — | — | — |

Reading it:

- SVM wins by about 5 points. A distance-based method has to spread 540 dimensions around every
  neighbour, while the RBF kernel learns a boundary.
- Manhattan beat Euclidean for KNN (CV macro F1 0.897 vs 0.874), a real gap, not rounding.
- K-means does not use the labels at all, so its numbers are silhouette and ARI: ARI 0.457 is moderate
  agreement, and the confusion is the expected one, sitting against standing.
- The remaining errors are physical: sitting vs standing (41 + 28 windows for SVM) and walking
  upstairs vs downstairs (36). Laying down is almost perfect (F1 0.998).

## Design decisions, with the reason

**Volunteer-disjoint split.** Windows from the same volunteer are correlated, so a random split lets
the model memorise people instead of activities. The dataset already ships a volunteer-disjoint
split and we keep it: 21 volunteers in training, 9 different ones in test, no overlap, enforced in
code. Changing the split settings changes every number in every notebook; notebook 01 says this in
one line and shows the three models on the same split so the comparison is honest.

**Every fitted transformation lives inside the training folds.** The scaler, and later the selectors
and the models, are fitted on training windows only, and the cross-validation is grouped by
volunteer so a volunteer never sits on both sides of a fold. `results/data_summary.json` records the
proof: after standardisation the training split has mean 0.000 and std 1.000, the test split keeps
mean -0.007 and std 0.862.

**The 21 duplicate columns stay in, documented.** Dropping them moves test macro F1 by less than
0.003 either way (`results/dedupe_check.json`), so the redundancy is documented rather than silently
removed.

**PCA hurts here and is reported as such.** In front of both models it lowers CV macro F1 (KNN 0.871,
SVM 0.899): the 540 published features already carry the signal. It stays in the project as an
option, for speed and for the 2-D plots.

**The team-designed features buy interpretability, not accuracy.** Two features computed from the raw
128-sample signals, no label and no statistic from another window:

- **Jerk Index (JI)**: mean |change of total acceleration| divided by mean total acceleration of the
  same window. Moving activities average 0.0866, the three static ones 0.0027, a 31.5x separation.
- **Angular-Linear Coupling (ALC)**: correlation between body acceleration magnitude and body rotation
  magnitude inside the window. Walking +0.16, upstairs -0.14: stairs rotate the phone while moving it.

Measured effect (`results/team_features.json`): KNN CV 0.8971 to 0.8975, SVM CV 0.9324 to 0.9315. The
published features already carry this information, so the two columns add explanation, not points.

## Dashboard

```bash
streamlit run app.py
```

Three pages: **Data** (sample rows, class balance, Jerk Index chart), **Models** (pick KNN, SVM or
K-means, set the parameters, see accuracy, macro P/R/F1 and the confusion matrix on the 9 test
volunteers), **Predict** (load a test window or type values, get the activity with its probability
plus the cluster). Screenshots are in `results/figures/dashboard_*.png`.

The dashboard fits the model when it starts and keeps it in memory for the session; it does not read a
saved model file, because none is committed. One SVM fit takes about 10 seconds, one KNN fit under a
second.

## What is not in the repository

- **The data** (61 MB): downloaded by `scripts/download_data.py`, see `data/README.md`.
- **The fitted scaler** (`models/scaler.joblib`): rebuilt by `python -m src.train` in seconds.
- **Trained model files**: nothing was saved as a model artefact. The trained results are the saved
  outputs inside the notebooks and the JSON in `results/`.

## Sources

- UCI Machine Learning Repository, *Human Activity Recognition Using Smartphones* (dataset 240).
- Anguita et al., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.
- scikit-learn documentation for `StandardScaler`, `KNeighborsClassifier`, `SVC`, `KMeans`.
