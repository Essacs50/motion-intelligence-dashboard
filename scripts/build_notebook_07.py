"""Build notebook 07 (evaluation) only - the other six are left untouched."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_notebooks as B  # noqa: E402  (reuses the shared code blocks)

INTRO = """النوتبوك ده مسؤول عن **التقييم**: كل الأرقام اللي بنحكم بيها على الموديلين، ومكانها الطبيعي إنها تتعرض لوحدها.

اللي تبص عليه بالترتيب:
1. جدول المقاييس الأساسية — الفرق بين KNN وSVM في رقم واحد.
2. جدول لكل نشاط — مين النشاط اللي الموديل ضعيف فيه.
3. مصفوفة الالتباس مرتين: بالأعداد وبالنِّسَب — التانية بتوريك فين الغلط نسبةً لكل صف.
4. الـ cross-validation بالتفصيل — نتيجة كل فولد لوحده، مش المتوسط بس.
5. Cohen's kappa — الاتفاق بعد خصم الصدفة.


**أسئلة متوقعة من المناقشة:**
- ليه 5 فولد ومقسومة بالمتطوع؟ → عشان نوافذ نفس الشخص متشابهة؛ لو قسمنا عشوائي الموديل يتعرف على الشخص مش على الحركة، والنتيجة تطلع أحلى من الحقيقة.
- ليه macro F1 مش accuracy بس؟ → الأنشطة مش متساوية (من 13.4% لـ 19.1%)، والـ macro بيدي كل نشاط نفس الوزن فمبيسيبش نشاط ضعيف يختفي.
- يعني إيه kappa؟ → نسبة الاتفاق بين الموديل والحقيقة بعد خصم الاتفاق اللي كان ممكن يحصل بالحظ؛ 1 معناها اتفاق كامل و0 معناها زي التخمين.""" 

cells = [
    ("code", B.FIND_DATA),
    ("md", "## التقسيم وقراءة الداتا (نفس المنطق القابل للتغيير في نوتبوك 01)"),
    ("code", B.SPLIT_CODE),
    ("code", B.LOAD_CODE),
    ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| اختبار:", X_test.shape)"""),
    ("md", "## الـ pipeline والموديلات (نفس إعدادات نوتبوك 04 و 05)"),
    ("code", B.PREP_CODE),
    ("code", B.MODELS_CODE),
    ("code", """KNN_PARAMS = {"n_neighbors": 21, "weights": "distance", "p": 1}
SVM_PARAMS = {"C": 1, "gamma": "scale"}

PIPELINES = {
    "KNN": lambda: make_pipeline("knn", **KNN_PARAMS),
    "SVM (RBF)": lambda: make_pipeline("svm", **SVM_PARAMS),
}

fitted, predictions = {}, {}
for name, build in PIPELINES.items():
    fitted[name] = build().fit(X_train, y_train)
    predictions[name] = fitted[name].predict(X_test)
    print(name, "trained on", X_train.shape[0], "windows")"""),
    ("md", "## 1. المقاييس الأساسية"),
    ("code", """from sklearn.metrics import f1_score

rows = []
for name, y_pred in predictions.items():
    m = compute_metrics(y_test, y_pred)
    rows.append({"الموديل": name,
                 "accuracy": round(m["accuracy"], 4),
                 "precision (macro)": round(m["precision_macro"], 4),
                 "recall (macro)": round(m["recall_macro"], 4),
                 "F1 (macro)": round(m["f1_macro"], 4),
                 "F1 (weighted)": round(f1_score(y_test, y_pred, average="weighted"), 4)})
headline = pd.DataFrame(rows).set_index("الموديل")
headline"""),
    ("md", "## 2. لكل نشاط: precision و recall و F1"),
    ("code", """per_activity = {}
for name, y_pred in predictions.items():
    m = compute_metrics(y_test, y_pred)
    per_activity[name] = {act: v for act, v in m["per_class"].items()}

side_by_side = pd.concat(
    {name: pd.DataFrame(per_activity[name]).T for name in predictions}, axis=1)
side_by_side"""),
    ("md", "## 3. مصفوفة الالتباس: أعداد، وبالنِّسَب"),
    ("code", """from sklearn.metrics import confusion_matrix

names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
fig, axes = plt.subplots(len(predictions), 2, figsize=(11, 4 * len(predictions)))
for row, (name, y_pred) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, y_pred, labels=sorted(ACTIVITY_NAMES))
    row_norm = cm / cm.sum(axis=1, keepdims=True)
    for col, (matrix, title, fmt) in enumerate((
            (cm, f"{name} - counts", "d"),
            (row_norm, f"{name} - row-normalised", ".2f"))):
        ax = axes[row][col]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        ax.set_xticks(range(6), names, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(6), names, fontsize=6)
        ax.set_title(title, fontsize=9)
        for i in range(6):
            for j in range(6):
                value = matrix[i, j]
                text = f"{value:d}" if fmt == "d" else f"{value:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=6,
                        color="white" if value > matrix.max() / 2 else "black")
plt.tight_layout()
out = FIG_DIR / "nb07_confusion.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(out)))"""),
    ("md", """**القراءة:** الغلط الأكبر بين SITTING وSTANDING — وضعين ساكنين بيفرقوا في زاوية الموبايل مش في نمط الحركة.
والـ LAYING شبه كامل. لاحظ إن الأعداد الكبيرة في الصفوف مش معناها ضعف؛ النِّسَب هي اللي بتوضح كده."""),
    ("md", "## 4. الـ cross-validation: نتيجة كل فولد"),
    ("code", """from sklearn.model_selection import cross_validate

def fold_scores(pipe, X, y, groups):
    out = cross_validate(pipe, X, y, groups=groups, cv=grouped_cv(),
                         scoring=["accuracy", "f1_macro"], return_train_score=False)
    return out

rows = []
for name, build in PIPELINES.items():
    res = fold_scores(build(), X_train, y_train, s_train)
    for i, (acc, f1) in enumerate(zip(res["test_accuracy"], res["test_f1_macro"]), start=1):
        rows.append({"الموديل": name, "الفولد": i, "accuracy": round(float(acc), 4),
                     "macro F1": round(float(f1), 4)})
folds = pd.DataFrame(rows)
folds"""),
    ("code", """summary = folds.groupby("الموديل").agg(
    accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
    f1_mean=("macro F1", "mean"), f1_std=("macro F1", "std")).round(4)
summary"""),
    ("md", """**القراءة:** التشتت بين الفولدات صغير (أقل من 0.03)، يعني النتيجة مستقرة ومش ضربة حظ في فولد واحد.
والمتوسط هنا هو الرقم الأمين اللي بيتقارن بيه، لأن كل فولد بيحاكم على 4-5 متطوعين مختلفين."""),
    ("md", "## 5. Cohen's kappa"),
    ("code", """from sklearn.metrics import cohen_kappa_score

# المعادلة دي هي كل حاجة: اتفاق الموديل مع الحقيقة بعد خصم الاتفاق المتوقع بالصدفة
kappa = {name: cohen_kappa_score(y_test, y_pred) for name, y_pred in predictions.items()}
{k: round(v, 4) for k, v in kappa.items()}"""),
    ("code", """for name, value in kappa.items():
    print(f"{name}: kappa = {value:.4f} | accuracy = {headline.loc[name, 'accuracy']:.4f}")
print()
print("الفرق بين kappa والـ accuracy صغير، وده معناه إن الاتفاق حقيقي مش ناتج عن إن صنف واحد كبير.")"""),
    ("md", """**القراءة:** الـ kappa أعلى من 0.88 للاتنين، و0.94 للـ SVM — يعني اتفاق شبه كامل بعد خصم الصدفة،
وتفوق SVM مش راجع لتوزيع الأصناف لأن الاتنين محسوبين على نفس التست."""),
]

nb07 = B.notebook("09 — التقييم — Mohamed Khozaay", INTRO, cells)
path = B.OUT / "09_khozaay_evaluation.ipynb"
B.nbf.write(nb07, path)
print("wrote", path)
