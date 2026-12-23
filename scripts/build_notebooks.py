"""Build the six self-contained project notebooks.

Every notebook carries its own code: it does not import from src/ and does not
call any script. The .py modules stay in the repo for the course's modular-code
requirement, but the notebooks stand on their own.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ shared code
FIND_DATA = '''# --- مكان المشروع والداتا (يشتغل في Colab من درايف وكمان محليًا) ---
import sys
from pathlib import Path

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

def find_project() -> Path:
    for c in [Path.cwd(), *Path.cwd().parents,
              Path("/content/drive/MyDrive/Pattern Recognition")]:
        if (c / "data" / "UCI HAR Dataset").exists():
            return c
    raise SystemExit("مش لاقي مجلد المشروع. افتح النوتبوك من داخل مجلد Pattern Recognition.")

PROJECT = find_project()
DATA_DIR = PROJECT / "data" / "UCI HAR Dataset"
FIG_DIR = PROJECT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams["figure.dpi"] = 110
print("project:", PROJECT)'''

SPLIT_CODE = '''# ===== التقسيم: كل الإعدادات في المكان ده =====
SPLIT_MODE = "official"          # "official" أو "custom"
CUSTOM_MODE = "by_subjects"      # "by_subjects" أو "by_percent"
CUSTOM_TEST_SUBJECTS = [2, 4, 9, 10, 12, 13, 18, 20, 24]   # غيّر الأرقام هنا
CUSTOM_TEST_PERCENT = 30
CUSTOM_RANDOM_STATE = 42

ALL_SUBJECTS = list(range(1, 31))
OFFICIAL_TRAIN_SUBJECTS = [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17,
                           19, 21, 22, 23, 25, 26, 27, 28, 29, 30]

def test_subjects() -> list[int]:
    if SPLIT_MODE == "official":
        return sorted(set(ALL_SUBJECTS) - set(OFFICIAL_TRAIN_SUBJECTS))
    if CUSTOM_MODE == "by_subjects":
        return sorted(CUSTOM_TEST_SUBJECTS)
    rng = np.random.RandomState(CUSTOM_RANDOM_STATE)
    n = max(1, int(round(len(ALL_SUBJECTS) * CUSTOM_TEST_PERCENT / 100)))
    return sorted(rng.choice(ALL_SUBJECTS, size=n, replace=False).tolist())

def train_subjects() -> list[int]:
    return sorted(set(ALL_SUBJECTS) - set(test_subjects()))

print("SPLIT_MODE:", SPLIT_MODE, "| train:", len(train_subjects()), "| test:", len(test_subjects()))
print("test volunteers:", test_subjects())'''

LOAD_CODE = '''# ===== قراءة الداتا =====
ACTIVITY_NAMES = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
                  4: "SITTING", 5: "STANDING", 6: "LAYING"}
RAW_CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y",
                "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]

def read_features(split: str) -> pd.DataFrame:
    plain = DATA_DIR / split / f"X_{split}.txt"
    gz = DATA_DIR / split / f"X_{split}.txt.gz"
    path = plain if plain.exists() else gz
    names = [line.split(maxsplit=1)[1].strip() for line in
             (DATA_DIR / "features.txt").read_text().strip().splitlines()]
    seen, unique = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            unique.append(f"{n}__dup{seen[n]}")
        else:
            seen[n] = 0
            unique.append(n)
    return pd.read_csv(path, sep=r"\\s+", header=None, names=unique)

def read_raw(split: str):
    return np.stack([np.loadtxt(DATA_DIR / split / "Inertial Signals" / f"{ch}_{split}.txt")
                     for ch in RAW_CHANNELS], axis=-1)

def load_halves(with_raw: bool = False):
    out = {}
    for split in ("train", "test"):
        out[split] = {
            "X": read_features(split),
            "y": pd.read_csv(DATA_DIR / split / f"y_{split}.txt", header=None)[0].to_numpy(int),
            "subjects": pd.read_csv(DATA_DIR / split / f"subject_{split}.txt", header=None)[0].to_numpy(int),
            "raw": read_raw(split) if with_raw else None,
        }
    return out

def apply_split(halves, with_raw: bool = False):
    """طبّق قاعدة التقسيم اللي فوق: official زي ما هي، أو custom بإعادة التجميع بالمتطوعين."""
    if SPLIT_MODE == "official":
        train, test = halves["train"], halves["test"]
    else:
        pooled = {k: np.concatenate([halves["train"][k], halves["test"][k]]) if k != "X"
                  else pd.concat([halves["train"]["X"], halves["test"]["X"]], ignore_index=True)
                  for k in ("X", "y", "subjects")}
        if with_raw:
            pooled["raw"] = np.concatenate([halves["train"]["raw"], halves["test"]["raw"]])
        tr_mask = np.isin(pooled["subjects"], train_subjects())
        te_mask = np.isin(pooled["subjects"], test_subjects())
        def pick(mask):
            d = {"X": pooled["X"].loc[mask].reset_index(drop=True), "y": pooled["y"][mask],
                 "subjects": pooled["subjects"][mask]}
            if with_raw:
                d["raw"] = pooled["raw"][mask]
            return d
        train, test = pick(tr_mask), pick(te_mask)
    shared = set(train["subjects"].tolist()) & set(test["subjects"].tolist())
    assert not shared, f"متطوع مشترك بين التدريب والاختبار: {shared}"
    return train, test'''

PREP_CODE = '''# ===== التنضيف والـ scaling =====
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class Winsorizer(BaseEstimator, TransformerMixin):
    """يقص كل عمود عند النسبة 1% و99% — الأرقام بتتحسب من التدريب بس."""
    def __init__(self, lower_pct=1.0, upper_pct=99.0):
        self.lower_pct, self.upper_pct = lower_pct, upper_pct
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.percentile(X, self.lower_pct, axis=0)
        self.upper_ = np.percentile(X, self.upper_pct, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

def cleaning_report(X_train: pd.DataFrame) -> dict:
    constant = [c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1]
    seen, duplicates = {}, []
    for col in X_train.columns:
        if col in constant:
            continue
        key = np.ascontiguousarray(X_train[col].to_numpy(float)).tobytes()
        if key in seen:
            duplicates.append(col)
        else:
            seen[key] = col
    q1, q3 = X_train.quantile(0.25), X_train.quantile(0.75)
    iqr = q3 - q1
    outliers = ((X_train < q1 - 3 * iqr) | (X_train > q3 + 3 * iqr)).sum(axis=0)
    return {"nan": int(X_train.isna().sum().sum()),
            "inf": int(np.isinf(X_train.to_numpy(float)).sum()),
            "constant": constant, "duplicates": duplicates,
            "outlier_pct": round(100 * outliers.sum() / X_train.size, 3)}'''

MODELS_CODE = '''# ===== الموديلات والتقييم =====
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

def make_pipeline(algorithm: str, **params) -> Pipeline:
    """winsorise -> standardise -> (اختياري PCA) -> classify."""
    steps = [("winsor", Winsorizer()), ("scaler", StandardScaler())]
    if params.pop("pca", None):
        from sklearn.decomposition import PCA
        steps.append(("pca", PCA(n_components=params.pop("pca_components"), random_state=42)))
    clf = KNeighborsClassifier(**params) if algorithm == "knn" else \\
          SVC(random_state=42, **params)
    return Pipeline(steps + [("clf", clf)])

def grouped_cv() -> StratifiedGroupKFold:
    """5 فولد، والمتطوع كله في فولد واحد — يمنع تسريب هوية الشخص."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

def cv_scores(pipe, X, y, groups) -> dict:
    s = cross_validate(pipe, X, y, groups=groups, cv=grouped_cv(),
                       scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"])
    return {"accuracy": round(float(s["test_accuracy"].mean()), 4),
            "f1_macro": round(float(s["test_f1_macro"].mean()), 4),
            "f1_macro_std": round(float(s["test_f1_macro"].std()), 4),
            "precision_macro": round(float(s["test_precision_macro"].mean()), 4),
            "recall_macro": round(float(s["test_recall_macro"].mean()), 4)}

def compute_metrics(y_true, y_pred) -> dict:
    labels = sorted(ACTIVITY_NAMES)
    names = [ACTIVITY_NAMES[i] for i in labels]
    report = classification_report(y_true, y_pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "per_class": {n: {"precision": round(report[n]["precision"], 4),
                              "recall": round(report[n]["recall"], 4),
                              "f1": round(report[n]["f1-score"], 4),
                              "support": int(report[n]["support"])} for n in names}}'''

TEAM_FEATURES_CODE = '''# ===== ميزتين الفريق، من الإشارة الخام لكل نافذة =====
CH = {name: i for i, name in enumerate(RAW_CHANNELS)}

def magnitude(raw, prefix):
    idx = [CH[f"{prefix}_x"], CH[f"{prefix}_y"], CH[f"{prefix}_z"]]
    return np.sqrt((raw[..., idx] ** 2).sum(axis=-1))

def jerk_index(raw):
    """متوسط التغير المفاجئ في مقدار العجلة ÷ متوسط المقدار نفسه."""
    total = magnitude(raw, "total_acc")
    denom = np.where(total.mean(axis=1) < 1e-8, 1e-8, total.mean(axis=1))
    return np.abs(np.diff(total, axis=1)).mean(axis=1) / denom

def angular_linear_coupling(raw):
    """ارتباط مقدار عجلة الجسم بمقدار دورانه في نفس النافذة."""
    a, g = magnitude(raw, "body_acc"), magnitude(raw, "body_gyro")
    ac, gc = a - a.mean(axis=1, keepdims=True), g - g.mean(axis=1, keepdims=True)
    num = (ac * gc).sum(axis=1)
    den = np.sqrt((ac ** 2).sum(axis=1) * (gc ** 2).sum(axis=1))
    return np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12), -1, 1)

def team_features(raw):
    return pd.DataFrame({"jerk_index": jerk_index(raw),
                         "angular_linear_coupling": angular_linear_coupling(raw)})'''

CLUSTER_CODE = '''# ===== K-means =====
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)

def kmeans_pipeline(k: int, n_init: int = 10) -> Pipeline:
    return Pipeline([("winsor", Winsorizer()), ("scaler", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=42))])

def scan_k(X, k_range=range(2, 10), sample_size=2500):
    rng = np.random.RandomState(42)
    rows = []
    for k in k_range:
        pipe = kmeans_pipeline(k, n_init=5).fit(X)
        Z = pipe.named_steps["scaler"].transform(pipe.named_steps["winsor"].transform(X))
        labels = pipe.named_steps["kmeans"].labels_
        idx = rng.choice(len(Z), size=min(sample_size, len(Z)), replace=False)
        rows.append({"k": k, "inertia": round(float(pipe.named_steps["kmeans"].inertia_), 1),
                     "silhouette": round(float(silhouette_score(Z[idx], labels[idx])), 4),
                     "calinski_harabasz": round(float(calinski_harabasz_score(Z, labels)), 1),
                     "davies_bouldin": round(float(davies_bouldin_score(Z, labels)), 4)})
    return pd.DataFrame(rows)

def evaluate_clusters(pipe, X_test, y_test):
    labels = pipe.predict(X_test)
    Z = pipe.named_steps["scaler"].transform(pipe.named_steps["winsor"].transform(X_test))
    return {"silhouette": round(float(silhouette_score(Z, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(Z, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(Z, labels)), 1),
            "adjusted_rand_index": round(float(adjusted_rand_score(y_test, labels)), 4),
            "normalized_mutual_info": round(float(normalized_mutual_info_score(y_test, labels)), 4)}, labels

def describe_clusters(labels, y_true):
    out = []
    for c in sorted(set(labels.tolist())):
        mask = labels == c
        counts = {ACTIVITY_NAMES[a]: int(np.sum(y_true[mask] == a)) for a in ACTIVITY_NAMES}
        top = max(counts, key=counts.get)
        out.append({"cluster": int(c), "size": int(mask.sum()), "dominant_activity": top,
                    "dominant_share": round(counts[top] / int(mask.sum()), 3),
                    "activity_counts": counts})
    return out'''


def notebook(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}")]
    for kind, text in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb

# ------------------------------------------------------------------ notebook 03
nb03 = notebook(
    "03 — KNN و SVM",
    "كل حاجة هنا مكتوبة جوه النوتبوك: التقسيم، الـ pipeline (تنضيف ← scaling)، تدريب KNN و SVM، "
    "والـ cross-validation المقسوم بالمتطوع، والتقييم على التسعة اللي الموديل ما شافهمش. "
    "أهم حاجة تبص عليها: منحنى k، وجدول الموديلين، ومصفوفة الالتباس.",
    [("code", FIND_DATA),
     ("md", "## التقسيم (نفس المنطق القابل للتغيير)"),
     ("code", SPLIT_CODE),
     ("code", LOAD_CODE),
     ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| اختبار:", X_test.shape)"""),
     ("md", "## الـ pipeline: كل حاجة بتتعلم من الداتا جوه فولد واحد"),
     ("code", PREP_CODE),
     ("code", MODELS_CODE),
     ("md", "## KNN: إيه أحسن k؟"),
     ("code", """rows = []
for k in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25):
    s = cv_scores(make_pipeline("knn", n_neighbors=k, weights="distance", p=2),
                  X_train, y_train, s_train)
    rows.append({"k": k, "CV accuracy": s["accuracy"], "CV macro F1": s["f1_macro"],
                 "std": s["f1_macro_std"]})
scan = pd.DataFrame(rows)
scan"""),
     ("code", """fig, ax = plt.subplots(figsize=(7, 3.2))
ax.errorbar(scan.k, scan["CV macro F1"], yerr=scan["std"], marker="o", capsize=3, color="#5b8db8")
ax.set_xlabel("k (neighbours)")
ax.set_ylabel("CV macro F1")
ax.set_title("KNN: effect of k (grouped 5-fold CV)")
ax.grid(alpha=0.3)
plt.tight_layout()
out = FIG_DIR / "nb03_k_curve.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(out)))"""),
     ("md", """## الموديلات النهائية

الإعدادات دي اختارها بحث الشبكة (كل تجربة اتسجلت في `results/trials_*.jsonl`)، والقرار كان على الـ CV مش على التست.
الـ Manhattan (p=1) كسب في KNN، وC=1 كسب في SVM."""),
     ("code", """KNN_PARAMS = {"n_neighbors": 21, "weights": "distance", "p": 1}
SVM_PARAMS = {"C": 1, "gamma": "scale"}

results = {}
for name, algo, params in (("KNN", "knn", KNN_PARAMS), ("SVM (RBF)", "svm", SVM_PARAMS)):
    cv = cv_scores(make_pipeline(algo, **params), X_train, y_train, s_train)
    fitted = make_pipeline(algo, **params).fit(X_train, y_train)
    m = compute_metrics(y_test, fitted.predict(X_test))
    results[name] = {"CV accuracy": round(cv["accuracy"], 4), "CV macro F1": round(cv["f1_macro"], 4),
                     "test accuracy": round(m["accuracy"], 4), "test macro F1": round(m["f1_macro"], 4),
                     "_cm": m["confusion_matrix"], "_per_class": m["per_class"]}
    print(f"{name}: CV acc={cv['accuracy']:.4f} F1={cv['f1_macro']:.4f} | "
          f"TEST acc={m['accuracy']:.4f} F1={m['f1_macro']:.4f}")

pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in results.items()})"""),
     ("md", "## مصفوفة الالتباس على المتطوعين التسعة"),
     ("code", """names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, res) in zip(axes, results.items()):
    cm = np.array(res["_cm"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6), names, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(6), names, fontsize=6)
    ax.set_title(name, fontsize=9)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
out = FIG_DIR / "nb03_confusion.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(out)))"""),
     ("md", "## F1 لكل نشاط"),
     ("code", """pd.DataFrame({name: {act: v["f1"] for act, v in res["_per_class"].items()}
              for name, res in results.items()})"""),
    ])

# ------------------------------------------------------------------ notebook 04
nb04 = notebook(
    "04 — K-means واختيار k",
    "K-means بيشتغل من غير وسوم. هنا بتشوف الـ elbow والـ silhouette، وبعدين اختيار k=6، "
    "وبعدها بس بنقارن بالأنشطة الحقيقية (ARI و NMI) — المقارنة دي حكم على النتيجة مش جزء من التدريب. "
    "أهم حاجة: جدول الكلاسترز ورسمة الكلاسترز جنب الأنشطة الحقيقية.",
    [("code", FIND_DATA),
     ("md", "## التقسيم وقراءة الداتا"),
     ("code", SPLIT_CODE),
     ("code", LOAD_CODE),
     ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train = train["X"], train["y"]
X_test, y_test = test["X"], test["y"]"""),
     ("md", "## الـ pipeline"),
     ("code", PREP_CODE),
     ("code", CLUSTER_CODE),
     ("md", "## اختيار k"),
     ("code", """scan = scan_k(X_train, k_range=range(2, 10))
scan"""),
     ("code", """fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
axes[0].plot(scan.k, scan.inertia, marker="o")
axes[0].set_title("Elbow (inertia)")
axes[1].plot(scan.k, scan.silhouette, marker="o", color="darkorange")
axes[1].set_title("Silhouette")
for ax in axes:
    ax.set_xlabel("k")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),
     ("md", """**القراءة:** الـ inertia بينزل بسلاسة من غير كوع حاد، والـ silhouette أعلى عند k=2 وبيقل بعد كده —
يعني الهندسة بتفضّل تقسيم خشن (ساكن / متحرك). بنختار **k=6** عشان يطابق الأنشطة الستة، والـ ARI هو اللي بيأكد إن الاختيار ده أحسن فعلاً."""),
     ("code", """pipe6 = kmeans_pipeline(6).fit(X_train)
m6, labels6 = evaluate_clusters(pipe6, X_test, y_test)
print("k=6 ->", m6)

pipe2 = kmeans_pipeline(2).fit(X_train)
m2, _ = evaluate_clusters(pipe2, X_test, y_test)
print("k=2 ->", m2)

pd.DataFrame(describe_clusters(labels6, y_test))"""),
     ("code", """pd.crosstab(pd.Series(labels6, name="cluster"),
            pd.Series([ACTIVITY_NAMES[i] for i in y_test], name="النشاط"))"""),
     ("code", """from sklearn.decomposition import PCA
Z = PCA(n_components=2, random_state=42).fit_transform(
    pipe6.named_steps["scaler"].transform(pipe6.named_steps["winsor"].transform(X_test)))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for c in np.unique(labels6):
    mask = labels6 == c
    axes[0].scatter(Z[mask, 0], Z[mask, 1], s=6, alpha=0.6, label=f"cluster {c}")
axes[0].legend(fontsize=7, markerscale=2)
axes[0].set_title("K-means (k=6)")
for i, name in ACTIVITY_NAMES.items():
    mask = y_test == i
    axes[1].scatter(Z[mask, 0], Z[mask, 1], s=6, alpha=0.6, label=name)
axes[1].legend(fontsize=6, markerscale=2)
axes[1].set_title("true activities")
for ax in axes:
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
plt.tight_layout()
plt.show()"""),
    ])

# ------------------------------------------------------------------ notebook 05
nb05 = notebook(
    "05 — ميزتين الفريق وأثرهم",
    "ميزتين من تصميمنا، محسوبين من الإشارة الخام لكل نافذة ومن غير أي وسوم:\n"
    "**Jerk Index** (قد إيه العجلة بتتغير فجأة نسبة لحركتها) و **Angular-Linear Coupling** (ارتباط عجلة الجسم بدورانه).\n"
    "وبعدين بنقيس بصراحة: بيفرقوا في الدقة ولا لأ؟ أهم حاجة: جدول المقارنة في الآخر.",
    [("code", FIND_DATA),
     ("md", "## التقسيم وقراءة الداتا (بالإشارة الخام)"),
     ("code", SPLIT_CODE),
     ("code", LOAD_CODE),
     ("code", """halves = load_halves(with_raw=True)
train, test = apply_split(halves, with_raw=True)
X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| إشارة خام:", train["raw"].shape)"""),
     ("md", "## الميزتين"),
     ("code", TEAM_FEATURES_CODE),
     ("code", """f_train = team_features(train["raw"])
f_test = team_features(test["raw"])

dynamic = np.isin(y_train, [1, 2, 3])
static = np.isin(y_train, [4, 5, 6])
print(f"Jerk Index — حركة: {f_train.jerk_index[dynamic].mean():.4f} | سكون: {f_train.jerk_index[static].mean():.4f} "
      f"| الفرق {f_train.jerk_index[dynamic].mean() / f_train.jerk_index[static].mean():.1f}×")
print(f"ALC — مشي: {f_train.angular_linear_coupling[y_train == 1].mean():.4f} | "
      f"صعود: {f_train.angular_linear_coupling[y_train == 2].mean():.4f} | "
      f"نزول: {f_train.angular_linear_coupling[y_train == 3].mean():.4f}")
f_train.head()"""),
     ("code", """df = f_train.copy()
df["activity"] = [ACTIVITY_NAMES[i] for i in y_train]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, col in zip(axes, ["jerk_index", "angular_linear_coupling"]):
    data = [df.loc[df.activity == ACTIVITY_NAMES[i], col].values for i in sorted(ACTIVITY_NAMES)]
    ax.boxplot(data, labels=[ACTIVITY_NAMES[i][:12] for i in sorted(ACTIVITY_NAMES)], showfliers=False)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=45, labelsize=6)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()"""),
     ("md", "## هل بيفرقوا في الدقة؟ نفس الموديل بالعمودين ومن غيرهم"),
     ("code", PREP_CODE),
     ("code", MODELS_CODE),
     ("code", """X_plus = pd.concat([X_train.reset_index(drop=True), f_train], axis=1)
Xt_plus = pd.concat([X_test.reset_index(drop=True), f_test], axis=1)

rows = []
for name, algo, params in (("KNN", "knn", {"n_neighbors": 21, "weights": "distance", "p": 1}),
                           ("SVM (RBF)", "svm", {"C": 1, "gamma": "scale"})):
    for label, X, Xt in (("561 عمود المنشورة", X_train, X_test), ("561 + ميزتينا", X_plus, Xt_plus)):
        cv = cv_scores(make_pipeline(algo, **params), X, y_train, s_train)
        test_f1 = compute_metrics(y_test, make_pipeline(algo, **params).fit(X, y_train).predict(Xt))["f1_macro"]
        rows.append({"الموديل": name, "الخصائص": label, "CV macro F1": round(cv["f1_macro"], 4),
                     "test macro F1": round(test_f1, 4)})
pd.DataFrame(rows)"""),
     ("md", """**النتيجة بصراحة:** الميزتين بيفصلوا الحركة عن السكون 31 مرة، لكن مابيحسنوش الدقة — الفرق في حدود 0.001 في الاتجاهين.
السبب إن الـ 561 عمود المنشورة فيها أصلاً معلومات الـ jerk والدوران. يعني ميزتينا بتضيف **تفسير** مش دقة، وده اللي بنقوله في المناقشة."""),
    ])

# ------------------------------------------------------------------ notebook 06
nb06 = notebook(
    "06 — النتايج النهائية وصور الريبورت",
    "بيجمع نتايج 03 و 04 و 05 في جدول واحد، وبيعرض صور الريبورت والداشبورد زي ما هي في المجلد — "
    "عشان تشوف الشكل النهائي قبل التسليم. الأرقام هنا مقروءة من ملفات results اللي النوتبوكات التانية كتبتها.",
    [("code", FIND_DATA),
     ("md", "## جدول ملخص الموديلات"),
     ("code", """import json
RES = PROJECT / "results"

def load(name):
    path = RES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

models = load("metrics_knn_svm.json")
kmeans = load("kmeans.json")
kmeans2 = load("kmeans_k2.json")
team = load("team_features.json")

rows = []
for v in models["models"].values():
    rows.append({"الموديل": v["name"],
                 "الإعدادات": ", ".join(f"{a}={b}" for a, b in v["best_params"].items()),
                 "CV accuracy": v["cv"]["accuracy"], "CV macro F1": v["cv"]["f1_macro"],
                 "test accuracy": v["test"]["accuracy"], "test macro F1": v["test"]["f1_macro"]})
pd.DataFrame(rows)"""),
     ("code", """print("K-means k=6 :", {k: kmeans[k] for k in ("silhouette", "adjusted_rand_index", "normalized_mutual_info")})
print("K-means k=2 :", {k: kmeans2[k] for k in ("silhouette", "adjusted_rand_index", "normalized_mutual_info")})
print()
pd.DataFrame(team["ablation"])"""),
     ("md", "## صور الريبورت"),
     ("code", """from IPython.display import Image, display

for name, caption in (
    ("confusion_svm.png", "SVM — مصفوفة الالتباس على المتطوعين التسعة"),
    ("model_comparison.png", "مقارنة KNN و SVM"),
    ("knn_k_curve.png", "KNN: أثر k"),
    ("kmeans_elbow.png", "K-means: elbow و silhouette"),
    ("kmeans_clusters.png", "K-means k=6 على التست"),
    ("team_features.png", "توزيع ميزتينا على الأنشطة"),
    ("dashboard_models.png", "الداشبورد — صفحة Models"),
    ("dashboard_predict.png", "الداشبورد — صفحة Predict"),
):
    path = FIG_DIR / name
    if path.exists():
        print(caption)
        display(Image(filename=str(path)))
    else:
        print("مش موجودة:", name)"""),
     ("md", """## الخلاصة اللي تتقال في المناقشة

1. التقسيم بالناس مش عشوائي، فالنتيجة على ناس جديدة فعلاً.
2. SVM أحسن من KNN بحوالي 5 نقط، وManhattan أنسب من Euclidean لـ KNN.
3. PCA قلّل الدقة هنا — الـ 561 عمود فيهم المعلومة.
4. K-means بيلقط الاستلقاء والسلالم، وبيخلط الجلوس بالوقوف.
5. ميزتينا بتفسّر الفرق بين الحركة والسكون لكن مابتزيدش الدقة."""),
    ])

# ------------------------------------------------------------------ notebook 01
nb01 = notebook(
    "01 — التقسيم وتوزيع الأنشطة",
    "بيعرض إزاي الداتا متقسمة دلوقتي (مين في التدريب ومين في التست) وكام نافذة لكل نشاط في كل جزء.\n"
    "الإعدادات في أول خلية تحت — غيّر `CUSTOM_TEST_SUBJECTS` وشغّل الخلايا تاني عشان تشوف التقسيم بيتغير.",
    [("code", FIND_DATA),
     ("md", "## إعدادات التقسيم (هنا بتغيّر)"),
     ("code", SPLIT_CODE),
     ("md", "## قراءة الداتا وتطبيق التقسيم"),
     ("code", LOAD_CODE),
     ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)

print(f"تدريب: {len(train['y'])} نافذة من {len(set(train['subjects'].tolist()))} متطوع")
print(f"اختبار: {len(test['y'])} نافذة من {len(set(test['subjects'].tolist()))} متطوع")
print("متطوعين مشتركين:", sorted(set(train['subjects'].tolist()) & set(test['subjects'].tolist())) or "مفيش")
print()
print("متطوعين التدريب:", sorted(set(train['subjects'].tolist())))
print("متطوعين الاختبار:", sorted(set(test['subjects'].tolist())))"""),
     ("md", "## جدول التوزيع"),
     ("code", """rows = []
for activity, name in ACTIVITY_NAMES.items():
    tr = int(np.sum(train["y"] == activity))
    te = int(np.sum(test["y"] == activity))
    rows.append({"النشاط": name, "تدريب": tr, "تدريب %": round(100 * tr / len(train["y"]), 2),
                 "اختبار": te, "اختبار %": round(100 * te / len(test["y"]), 2)})
table = pd.DataFrame(rows)
table.loc[len(table)] = {"النشاط": "الإجمالي", "تدريب": len(train["y"]), "تدريب %": 100.0,
                         "اختبار": len(test["y"]), "اختبار %": 100.0}
table"""),
     ("md", "## الرسومات"),
     ("code", """names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
tr_counts = [int(np.sum(train["y"] == i)) for i in sorted(ACTIVITY_NAMES)]
te_counts = [int(np.sum(test["y"] == i)) for i in sorted(ACTIVITY_NAMES)]

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(names))
ax.bar(x - 0.2, tr_counts, 0.4, label=f"train ({len(set(train['subjects'].tolist()))} volunteers)")
ax.bar(x + 0.2, te_counts, 0.4, label=f"test ({len(set(test['subjects'].tolist()))} volunteers)")
ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("windows")
ax.set_title("Windows per activity in each split")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()"""),
     ("code", """fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
for ax, part, label in ((axes[0], train, "train"), (axes[1], test, "test")):
    counts = pd.Series(part["subjects"]).value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#5b8db8")
    ax.set_title(f"{label}: windows per volunteer ({len(counts)})")
    ax.set_xlabel("volunteer id")
    ax.tick_params(axis="x", labelsize=6, rotation=90)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("windows")
plt.tight_layout()
plt.show()"""),
     ("md", """## جرّب بنفسك

غيّر `CUSTOM_TEST_SUBJECTS` في الخلية اللي فوق وخلي `SPLIT_MODE = "custom"`، وبعدين شغّل من خلية "قراءة الداتا" لتحت.
الجدول والرسومات هيتغيروا، ولو حطيت نفس المتطوع في التدريب والاختبار الكود هيقف برسالة واضحة."""),
     ("md", """## مقارنة الموديلات على نفس التقسيم

هنا بيشتغل KNN و SVM و K-means على نفس الداتا ونفس التقسيم اللي فوق، وبيطلعوا في جدول واحد:
accuracy و macro F1 و kappa للـ supervised، و silhouette و ARI للـ K-means.

**أي تغيير في إعدادات التقسيم فوق (SPLIT_MODE أو CUSTOM_TEST_SUBJECTS) بيغيّر كل رقم في الجدول ده لما تعيد التشغيل** — لأن كل موديل بيتدرب ويتقاس على نفس النصيب اللي اختارته."""),
     ("code", PREP_CODE),
     ("code", MODELS_CODE),
     ("code", CLUSTER_CODE),
     ("code", """X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| اختبار:", X_test.shape)"""),
     ("code", """from sklearn.metrics import cohen_kappa_score

KNN_PARAMS = {"n_neighbors": 21, "weights": "distance", "p": 1}
SVM_PARAMS = {"C": 1, "gamma": "scale"}

rows = []
for name, algo, params in (("KNN", "knn", KNN_PARAMS), ("SVM (RBF)", "svm", SVM_PARAMS)):
    cv = cv_scores(make_pipeline(algo, **params), X_train, y_train, s_train)
    y_pred = make_pipeline(algo, **params).fit(X_train, y_train).predict(X_test)
    m = compute_metrics(y_test, y_pred)
    rows.append({"الموديل": name,
                 "accuracy": round(m["accuracy"], 4),
                 "macro F1": round(m["f1_macro"], 4),
                 "CV macro F1": cv["f1_macro"],
                 "kappa": round(float(cohen_kappa_score(y_test, y_pred)), 4),
                 "silhouette": "—", "ARI": "—"})

km = kmeans_pipeline(6).fit(X_train)
km_metrics, km_labels = evaluate_clusters(km, X_test, y_test)
rows.append({"الموديل": "K-means (k=6)",
             "accuracy": "—", "macro F1": "—", "CV macro F1": "—", "kappa": "—",
             "silhouette": km_metrics["silhouette"],
             "ARI": km_metrics["adjusted_rand_index"]})

comparison = pd.DataFrame(rows).set_index("الموديل")
comparison"""),
     ("md", """**القراءة في سطر:** SVM أحسن من KNN بحوالي 5 نقط، والـ kappa بتقول نفس الحكاية بعد خصم الصدفة (0.944 مقابل 0.886).
الـ K-means مختلف في طبيعته — مش بيستخدم الوسوم — فأرقامه silhouette و ARI: الـ ARI 0.457 يعني اتفاق متوسط مع الأنشطة الحقيقية، وده متوقع لأن الجلوس والوقوف بيتلخبطوا فيه."""),
    ])

# ------------------------------------------------------------------ notebook 02
nb02 = notebook(
    "02 — التحميل والتنضيف والـ Scaling",
    "بيوريك الداتا الخام: شكلها، القيم الناقصة، الأعمدة المكررة، القيم المتطرفة، وبعدين الـ scaling — "
    "وليه بيتحسب على التدريب بس. في الآخر رسمة لنافذة مشي ونافذة جلوس.",
    [("code", FIND_DATA),
     ("md", "## التقسيم وقراءة الداتا (نفس منطق نوتبوك 01)"),
     ("code", SPLIT_CODE),
     ("code", LOAD_CODE),
     ("code", """halves = load_halves(with_raw=True)
train, test = apply_split(halves, with_raw=True)

X_train, y_train = train["X"], train["y"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| اختبار:", X_test.shape)
print("إشارة خام:", train["raw"].shape, "= 128 عينة × 9 قنوات لكل نافذة")
X_train.iloc[:5, :6]"""),
     ("md", "## التنضيف"),
     ("code", PREP_CODE),
     ("code", """report = cleaning_report(X_train)
print("قيم ناقصة:", report["nan"], "| لا نهائية:", report["inf"])
print("أعمدة ثابتة:", len(report["constant"]))
print("أعمدة مكررة:", len(report["duplicates"]))
print("نسبة القيم برّه 3×IQR:", report["outlier_pct"], "%")
print()
print("أمثلة من المكرر:", report["duplicates"][:6])"""),
     ("md", """**ليه فيه أعمدة مكررة؟** في إشارات المقدار إحصائية `sma()` = `mean()` بالظبط (الإشارة كلها موجبة)،
وأعمدة `tGravityAccMag-*` طلعت نسخة حرفية من `tBodyAccMag-*` لأن مقدار الجذب ثابت تقريبًا 1g."""),
     ("md", "## الـ Scaling: من التدريب بس"),
     ("code", """probe = "tBodyAcc-mean()-X"
col = X_train.columns.get_loc(probe)

winsor = Winsorizer().fit(X_train)
scaler = StandardScaler().fit(winsor.transform(X_train))      # fit على التدريب فقط

tr_scaled = scaler.transform(winsor.transform(X_train))[:, col]
te_scaled = scaler.transform(winsor.transform(X_test))[:, col]

print(f"{probe}")
print(f"قبل: train mean={X_train[probe].mean():.4f} std={X_train[probe].std():.4f} | "
      f"test mean={X_test[probe].mean():.4f} std={X_test[probe].std():.4f}")
print(f"بعد: train mean={tr_scaled.mean():.4f} std={tr_scaled.std():.4f} | "
      f"test mean={te_scaled.mean():.4f} std={te_scaled.std():.4f}")
print()
print("التدريب بقى 0 و1 بالظبط، والاختبار لأ — دليل إن الـ scaler عمره ما شاف الاختبار.")"""),
     ("code", """fig, axes = plt.subplots(1, 2, figsize=(9.5, 3))
axes[0].hist(X_train[probe], bins=50, color="#5b8db8")
axes[0].set_title(f"before: {probe}")
axes[1].hist(tr_scaled, bins=50, alpha=0.7, label="train", color="#5b8db8")
axes[1].hist(te_scaled, bins=50, alpha=0.5, label="test", color="#d9534f")
axes[1].set_title("after: z-score with training statistics")
axes[1].set_xlim(-5, 5)
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),
     ("md", "## الإشارة الخام: مشي ضد جلوس"),
     ("code", """fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.2), sharex=True)
for ax, activity, title in ((axes[0], 1, "WALKING"), (axes[1], 4, "SITTING")):
    idx = int(np.where(y_train == activity)[0][0])
    window = train["raw"][idx]
    for c, axis_name in zip((6, 7, 8), ("x", "y", "z")):
        ax.plot(window[:, c], linewidth=1, label=f"total_acc_{axis_name}")
    ax.set_title(f"{title} - one window (128 samples = 2.56 s)")
    ax.set_ylabel("g")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
axes[1].set_xlabel("sample (50 Hz)")
plt.tight_layout()
plt.show()"""),
    ])

NOTEBOOKS = {
    "01_split_and_distribution": nb01,
    "02_loading_cleaning_scaling": nb02,
    "03_knn_svm": nb03,
    "04_kmeans": nb04,
    "05_team_features": nb05,
    "06_results_and_figures": nb06,
}

if __name__ == "__main__":
    import sys
    wanted = sys.argv[1:] or list(NOTEBOOKS)
    for name, nb in NOTEBOOKS.items():
        if not any(name.startswith(w) for w in wanted):
            continue
        path = OUT / f"{name}.ipynb"
        nbf.write(nb, path)
        print("wrote", path.name)
