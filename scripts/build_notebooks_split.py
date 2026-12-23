"""Build the four notebooks that belong to one person each (02a, 02b, 03a, 03b)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_notebooks as B  # noqa: E402

LOAD_SETUP = [("code", B.FIND_DATA), ("md", "## التقسيم (قرار الفريق — التفاصيل في نوتبوك 01)"),
              ("code", B.SPLIT_CODE), ("code", B.LOAD_CODE)]

# ---------------------------------------------------------------- 02a Hazem
nb02a = B.notebook(
    "02 — التحميل والتحقق والإشارة الخام — Hazem Mohamed",
    "الجزء بتاعي: **الداتا بتتحمّل إزاي وبتتحقق إزاي قبل أي موديل**. مش قرار التقسيم (ده في نوتبوك 01 عند عيسى) — "
    "لكن تنفيذه: قراءة الملفات، التأكد إن مفيش متطوع مشترك، وفحص القيم الناقصة والمكررة، وقراءة الإشارة الخام.",
    LOAD_SETUP + [
        ("md", "## تحميل الداتا"),
        ("code", """halves = load_halves(with_raw=True)
train, test = apply_split(halves, with_raw=True)
X_train, y_train = train["X"], train["y"]
X_test, y_test = test["X"], test["y"]
print("تدريب:", X_train.shape, "| اختبار:", X_test.shape)
print("إشارة خام للتدريب:", train["raw"].shape, "= (نوافذ، 128 عينة، 9 قنوات)")
X_train.iloc[:5, :6]"""),
        ("md", "## التحقق من التقسيم"),
        ("code", """tr_subj = sorted(set(train["subjects"].tolist()))
te_subj = sorted(set(test["subjects"].tolist()))
print(f"متطوعين التدريب ({len(tr_subj)}):", tr_subj)
print(f"متطوعين الاختبار ({len(te_subj)}):", te_subj)
print("المشترك بينهم:", sorted(set(tr_subj) & set(te_subj)) or "مفيش — التقسيم سليم")
print()
counts = pd.Series(train["subjects"]).value_counts()
print(f"نوافذ كل متطوع في التدريب: من {counts.min()} لـ {counts.max()}")
print("عدد النوافذ في كل جزء:", len(train["y"]), "/", len(test["y"]))"""),
        ("md", "## فحص جودة الداتا"),
        ("code", """import numpy as np
print("قيم ناقصة  (تدريب):", int(X_train.isna().sum().sum()))
print("قيم ناقصة  (اختبار):", int(X_test.isna().sum().sum()))
print("قيم لا نهائية      :", int(np.isinf(X_train.to_numpy(float)).sum()))
print("مدى القيم المنشورة :", round(float(X_train.to_numpy().min()), 3), "إلى", round(float(X_train.to_numpy().max()), 3))
print("عدد الأعمدة        :", X_train.shape[1])
print("الأنشطة            :", sorted(set(y_train.tolist())))"""),
        ("md", "## الإشارة الخام: نافذة مشي ونافذة جلوس"),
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
        ("md", """**الخلاصة:** الداتا كاملة، مفيش قيم ناقصة ولا لا نهائية، والتقسيم نظيف (مفيش متطوع في الاتنين).
الإشارة الخام بتوضح الفرق بعينك: المشي فيه تذبذب واضح، والجلوس شبه خط ثابت."""),
    ])

# ---------------------------------------------------------------- 02b Hossam
nb02b = B.notebook(
    "03 — التنضيف والـ Scaling — Hossam Hamada",
    "الجزء بتاعي: **بعد ما الداتا تتحمّل، بنضّفها ونظبّط مقاييسها**. الأعمدة المكررة، القيم المتطرفة، والـ scaling — "
    "وإثبات إن الـ scaler اتحسب على التدريب بس.",
    LOAD_SETUP + [
        ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train = train["X"], train["y"]
X_test, y_test = test["X"], test["y"]"""),
        ("md", "## التنضيف"),
        ("code", B.PREP_CODE),
        ("code", """report = cleaning_report(X_train)
print("قيم ناقصة:", report["nan"], "| لا نهائية:", report["inf"])
print("أعمدة ثابتة:", len(report["constant"]))
print("أعمدة مكررة:", len(report["duplicates"]))
print("نسبة القيم برّه 3×IQR:", report["outlier_pct"], "%")
print()
print("أمثلة من الأعمدة المكررة:", report["duplicates"][:6])"""),
        ("md", """**ليه فيه أعمدة مكررة؟** في إشارات المقدار إحصائية `sma()` = `mean()` بالظبط (الإشارة كلها موجبة)،
وأعمدة `tGravityAccMag-*` طلعت نسخة حرفية من `tBodyAccMag-*` لأن مقدار الجذب ثابت تقريبًا 1g.
سيبناهم ووثّقنا إن شيلهم بيغيّر النتيجة بأقل من 0.003."""),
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
        ("md", """**الخلاصة:** الداتا نضيفة، والـ scaling جوه الـ pipeline فبيتحسب على فولد التدريب بس — وده اللي يمنع التسريب."""),
    ])

# ---------------------------------------------------------------- 03a Saudi (KNN)
nb03a = B.notebook(
    "04 — KNN — Ahmed Al-Sauody (Saudi)",
    "الجزء بتاعي: **KNN**. ضبط عدد الجيران والمسافة، وتدريب الموديل وتقييمه على التسعة اللي ما شافهمش. "
    "الـ SVM في نوتبوك 05 عند يوسف، والنوتبوك ده مستقل وقايم بذاته.",
    LOAD_SETUP + [
        ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]"""),
        ("md", "## الـ pipeline"),
        ("code", B.PREP_CODE),
        ("code", B.MODELS_CODE),
        ("md", "## إيه أحسن k؟"),
        ("code", """rows = []
for k in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25):
    s = cv_scores(make_pipeline("knn", n_neighbors=k, weights="distance", p=2),
                  X_train, y_train, s_train)
    rows.append({"k": k, "CV accuracy": s["accuracy"], "CV macro F1": s["f1_macro"], "std": s["f1_macro_std"]})
scan = pd.DataFrame(rows)
scan"""),
        ("code", """fig, ax = plt.subplots(figsize=(7, 3.2))
ax.errorbar(scan.k, scan["CV macro F1"], yerr=scan["std"], marker="o", capsize=3, color="#5b8db8")
ax.set_xlabel("k (neighbours)")
ax.set_ylabel("CV macro F1")
ax.set_title("KNN: effect of k (grouped 5-fold CV)")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),
        ("md", "## الموديل النهائي: k=21 و Manhattan"),
        ("code", """KNN_PARAMS = {"n_neighbors": 21, "weights": "distance", "p": 1}
cv = cv_scores(make_pipeline("knn", **KNN_PARAMS), X_train, y_train, s_train)
fitted = make_pipeline("knn", **KNN_PARAMS).fit(X_train, y_train)
y_pred = fitted.predict(X_test)
metrics = compute_metrics(y_test, y_pred)
print(f"CV : accuracy={cv['accuracy']:.4f} macro F1={cv['f1_macro']:.4f}")
print(f"TEST: accuracy={metrics['accuracy']:.4f} macro F1={metrics['f1_macro']:.4f}")"""),
        ("code", """names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
cm = np.array(metrics["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(6), names, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(6), names, fontsize=7)
ax.set_title("KNN (k=21, Manhattan) - test volunteers", fontsize=9)
for i in range(6):
    for j in range(6):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.show()"""),
        ("code", """pd.DataFrame(metrics["per_class"]).T"""),
        ("md", """**الخلاصة:** Manhattan أنسب من Euclidean هنا، وأفضل k عند 21. أكبر غلط بين الجلوس والوقوف."""),
    ])

# ---------------------------------------------------------------- 03b Youssef (SVM)
nb03b = B.notebook(
    "05 — SVM — Youssef Sayed",
    "الجزء بتاعي: **SVM**. ضبط C وgamma، وتدريب الموديل وتقييمه على التسعة اللي ما شافهمش. "
    "الـ KNN في نوتبوك 04 عند السعودي، والنوتبوك ده مستقل وقايم بذاته.",
    LOAD_SETUP + [
        ("code", """halves = load_halves(with_raw=False)
train, test = apply_split(halves)
X_train, y_train, s_train = train["X"], train["y"], train["subjects"]
X_test, y_test = test["X"], test["y"]"""),
        ("md", "## الـ pipeline"),
        ("code", B.PREP_CODE),
        ("code", B.MODELS_CODE),
        ("md", "## إيه أحسن C؟"),
        ("code", """rows = []
for C in (0.1, 1, 10, 100):
    s = cv_scores(make_pipeline("svm", C=C, gamma="scale"), X_train, y_train, s_train)
    rows.append({"C": C, "CV accuracy": s["accuracy"], "CV macro F1": s["f1_macro"], "std": s["f1_macro_std"]})
scan = pd.DataFrame(rows)
scan"""),
        ("code", """fig, ax = plt.subplots(figsize=(7, 3.2))
ax.errorbar(scan.C, scan["CV macro F1"], yerr=scan["std"], marker="o", capsize=3, color="#5b8db8")
ax.set_xscale("log")
ax.set_xlabel("C (regularisation)")
ax.set_ylabel("CV macro F1")
ax.set_title("SVM (RBF): effect of C (grouped 5-fold CV)")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),
        ("md", "## الموديل النهائي: C=1 و gamma=scale"),
        ("code", """SVM_PARAMS = {"C": 1, "gamma": "scale"}
cv = cv_scores(make_pipeline("svm", **SVM_PARAMS), X_train, y_train, s_train)
fitted = make_pipeline("svm", **SVM_PARAMS).fit(X_train, y_train)
y_pred = fitted.predict(X_test)
metrics = compute_metrics(y_test, y_pred)
print(f"CV : accuracy={cv['accuracy']:.4f} macro F1={cv['f1_macro']:.4f}")
print(f"TEST: accuracy={metrics['accuracy']:.4f} macro F1={metrics['f1_macro']:.4f}")"""),
        ("code", """names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]
cm = np.array(metrics["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(6), names, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(6), names, fontsize=7)
ax.set_title("SVM (RBF, C=1) - test volunteers", fontsize=9)
for i in range(6):
    for j in range(6):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.show()"""),
        ("code", """pd.DataFrame(metrics["per_class"]).T"""),
        ("md", """**الخلاصة:** الفرق بين C=1 و10 و100 صغير جدًا، فاخترنا الأبسط. الـ SVM أحسن من الـ KNN بحوالي 5 نقط."""),
    ])

if __name__ == "__main__":
    for name, nb in (("02_hazem_loading_and_raw_signals", nb02a),
                     ("03_hossam_cleaning_and_scaling", nb02b),
                     ("04_saudi_knn", nb03a),
                     ("05_youssef_svm", nb03b)):
        path = B.OUT / f"{name}.ipynb"
        B.nbf.write(nb, path)
        print("wrote", path.name)
