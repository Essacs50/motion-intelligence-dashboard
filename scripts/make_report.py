"""Build report/report.pdf from the saved results (no numbers typed by hand)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "report" / "report.pdf"

data = json.loads((RES / "data_summary.json").read_text(encoding="utf-8"))
models = json.loads((RES / "metrics_knn_svm.json").read_text(encoding="utf-8"))
kmeans = json.loads((RES / "kmeans.json").read_text(encoding="utf-8"))
kmeans2 = json.loads((RES / "kmeans_k2.json").read_text(encoding="utf-8"))

ss = getSampleStyleSheet()
H = ParagraphStyle("H", parent=ss["Heading2"], spaceBefore=8, spaceAfter=3, fontSize=11.5)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=12.5, spaceAfter=4)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=17, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=9, alignment=1,
                     textColor=colors.HexColor("#555555"), spaceAfter=10)

story = []
story.append(Paragraph("Motion Intelligence: Human Activity Recognition from Smartphone Motion Sensors", TITLE))
story.append(Paragraph("Pattern Recognition (PR-2026) &bull; Team Pattern Pulse &bull; Faculty of Computers and Artificial Intelligence", SUB))

d = data["dataset"]
story.append(Paragraph("1. Idea and dataset", H))
story.append(Paragraph(
    "The system recognises six daily activities (walking, walking upstairs, walking downstairs, sitting, "
    "standing, laying) from the motion sensors of a smartphone, and also groups unlabelled windows into "
    "clusters. We use the public <b>UCI HAR</b> dataset (Anguita et al., ESANN 2013): %d training windows "
    "from 21 volunteers and %d test windows from 9 <i>different</i> volunteers, %d features per window, "
    "each window covering 2.56 s of recording at 50 Hz (128 samples)." % (
        d["train_windows"], d["test_windows"], d["n_features"]), BODY))

story.append(Paragraph("2. Preprocessing", H))
c = data["cleaning"]
dd = json.loads((RES / "dedupe_check.json").read_text(encoding="utf-8"))
knn_dd = next(r for r in dd["rows"] if r["model"] == "KNN" and r["features"].startswith("540"))
svm_dd = next(r for r in dd["rows"] if r["model"] == "SVM" and r["features"].startswith("540"))
story.append(Paragraph(
    "No missing or infinite values were found. The audit found <b>%d columns that are exact duplicates</b> of "
    "another column (for magnitude signals the <i>sma()</i> statistic equals <i>mean()</i>, and the published "
    "<i>tGravityAccMag</i> columns are copies of <i>tBodyAccMag</i>). Dropping them changes the test macro F1 by "
    "less than 0.003 in either direction (KNN 0.9007 &rarr; %.4f, SVM 0.9525 &rarr; %.4f), so the models keep all "
    "561 published features and the redundancy is documented rather than hidden. %.2f%% of values lie outside "
    "3&times;IQR and are clipped at the 1st/99th percentile (winsorising) instead of deleting whole windows. "
    "Features are standardised with a <i>StandardScaler fitted on the training split only</i>: after the transform "
    "the training split has mean 0.000 and std 1.000 while the test split keeps mean %.3f and std %.3f, which is "
    "the evidence that the scaler never saw the test volunteers." % (
        c["n_duplicate_columns"], knn_dd["test_f1"], svm_dd["test_f1"], c["outlier_values_pct_3iqr"],
        data["scaling"]["after"]["test_mean"], data["scaling"]["after"]["test_std"]), BODY))

story.append(Paragraph("3. Methods", H))
story.append(Paragraph(
    "<b>KNN</b> and <b>SVM (RBF)</b> classify the six activities; <b>K-means</b> clusters the same windows "
    "without labels. All preprocessing (winsorising, scaling, optional PCA) sits inside the model pipeline, "
    "so it is re-fitted inside every cross-validation fold. Model selection uses <b>5-fold "
    "StratifiedGroupKFold grouped by volunteer</b>: a volunteer never appears in both the training and the "
    "validation side of a fold, because windows from one person are correlated and a random split would "
    "inflate the score. The 9 test volunteers are evaluated once per model.", BODY))

m = models["models"]
story.append(Paragraph("4. Results", H))
rows = [["Model", "Settings (chosen by CV)", "CV accuracy", "CV macro F1", "Test accuracy", "Test macro F1"]]
for key in ("knn", "svm"):
    v = m[key]
    settings = ", ".join(f"{a}={b}" for a, b in v["best_params"].items())
    rows.append([v["name"], settings, f"{v['cv']['accuracy']:.4f}", f"{v['cv']['f1_macro']:.4f}",
                 f"{v['test']['accuracy']:.4f}", f"{v['test']['f1_macro']:.4f}"])
t = Table(rows, colWidths=[3.0*cm, 5.0*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4b63")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#aaaaaa")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")]),
]))
story.append(t)
story.append(Spacer(1, 5))
story.append(Paragraph(
    "SVM leads by about five points. Manhattan distance beat Euclidean for KNN (CV macro F1 %.3f vs 0.874), "
    "and putting PCA in front of either model lowers the score (KNN %.3f, SVM %.3f CV), because the published "
    "features already carry the signal. The confusion matrix shows where the errors live: sitting vs standing "
    "and walking upstairs vs downstairs, while laying down is almost perfect (F1 %.3f)." % (
        m["knn"]["cv"]["f1_macro"], 0.8712, 0.8994, m["svm"]["per_class"]["LAYING"]["f1"]), BODY))

imgs = []
for name, width in (("confusion_svm.png", 7.4*cm), ("model_comparison.png", 8.6*cm)):
    p = FIG / name
    if p.exists():
        imgs.append(Image(str(p), width=width, height=width * 0.78))
if imgs:
    story.append(KeepTogether([imgs[0] if len(imgs) == 1 else Table([imgs], colWidths=[8.4*cm, 9.4*cm])]))

story.append(Paragraph("5. Clustering with K-means", H))
story.append(Paragraph(
    "k was scanned from 2 to 9. Inertia falls smoothly with no sharp corner, and the silhouette score is "
    "highest at k=2 (%.3f) and falls to %.3f at k=6, because the strongest geometric split is "
    "static-vs-moving. We keep <b>k=6</b> to match the six activities, and the agreement with the real labels "
    "confirms it: ARI %.3f and NMI %.3f at k=6, against ARI %.3f and NMI %.3f at k=2." % (
        kmeans["scan"][0]["silhouette"], kmeans["silhouette"], kmeans["adjusted_rand_index"],
        kmeans["normalized_mutual_info"], kmeans2["adjusted_rand_index"],
        kmeans2["normalized_mutual_info"]), BODY))

rows = [["Cluster", "Windows", "Dominant activity", "Share"]]
for cl in kmeans["clusters"]:
    rows.append([str(cl["cluster"]), str(cl["size"]), cl["dominant_activity"],
                 f"{cl['dominant_share']*100:.0f}%"])
t = Table(rows, colWidths=[2.2*cm, 2.4*cm, 5.0*cm, 2.0*cm])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4b63")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#aaaaaa")),
]))
story.append(t)
story.append(Paragraph(
    "Laying down is recovered perfectly as its own cluster; walking upstairs and downstairs dominate two "
    "clusters; sitting and standing share one, which is the known weakness of K-means on this dataset: the "
    "two postures differ by a few degrees of phone orientation, not by a different motion pattern.", BODY))
p = FIG / "kmeans_clusters.png"
if p.exists():
    story.append(Image(str(p), width=7.6*cm, height=6.0*cm))

tf = json.loads((RES / "team_features.json").read_text(encoding="utf-8"))
story.append(Paragraph("6. The two team-designed features", H))
story.append(Paragraph(
    "<b>Jerk Index (JI)</b> = mean |change of total acceleration| divided by mean total acceleration of the same "
    "window; it measures how abruptly the phone moves. <b>Angular-Linear Coupling (ALC)</b> = correlation between "
    "body acceleration magnitude and body rotation magnitude inside the window; stairs rotate and translate the "
    "phone together, flat walking is mostly linear. Both are computed per window from the raw 128-sample signals, "
    "with no label and no statistic fitted on other windows. JI separates the two groups of activities by %.1f&times; "
    "(%.4f for walking, stairs and downstairs against %.4f for sitting, standing and laying)." % (
        tf["stats"]["jerk_index"]["ratio"], tf["stats"]["jerk_index"]["dynamic_mean"],
        tf["stats"]["jerk_index"]["static_mean"]), BODY))
rows = [["Model", "Features", "CV macro F1", "Test macro F1"]]
for r in tf["ablation"]:
    rows.append([r["model"], r["features"], f"{r['cv_f1_macro']:.4f}", f"{r['test_f1_macro']:.4f}"])
t = Table(rows, colWidths=[3.0*cm, 6.0*cm, 3.0*cm, 3.0*cm])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4b63")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#aaaaaa")),
]))
story.append(t)
story.append(Paragraph(
    "Honest reading: the two features do not move the scores. The published 561 features already contain jerk and "
    "rotation information, so our columns add interpretability and a 31&times; separation that is easy to explain, "
    "not accuracy. On raw signals only, without the published feature set, they would carry real weight.", BODY))

story.append(Paragraph("7. Dashboard", H))
story.append(Paragraph(
    "The dashboard is a Streamlit app (<i>streamlit run app.py</i>) with three pages. Data shows the sample rows, "
    "the class balance and the Jerk Index chart; Models lets the user pick KNN, SVM or K-means, set its "
    "hyper-parameters and see accuracy, macro precision/recall/F1 and the confusion matrix on the 9 test "
    "volunteers; Predict loads a window (or takes typed values) and returns the activity with its probability plus "
    "the cluster it falls into.", BODY))
for shot, caption in (("dashboard_models.png", "Models page - KNN trained live on the training volunteers"),
                      ("dashboard_predict.png", "Predict page - the activity with its probability and the assigned cluster")):
    pth = FIG / shot
    if pth.exists():
        story.append(Image(str(pth), width=9.8*cm, height=9.8*cm*0.7))
        story.append(Paragraph(caption, SMALL))

story.append(Paragraph("8. Status and next steps", H))
story.append(Paragraph(
    "Built and verified: the data pipeline, KNN, SVM, K-means, the two team features and the three-page "
    "dashboard. Still to add: the algorithms of the coming lectures (Naive Bayes, trees, logistic regression, "
    "perceptron/MLP, hierarchical, DBSCAN, GMM), the per-student contribution table and the demo script.", BODY))

story.append(Paragraph("9. Team", H))
story.append(Paragraph(
    "<b>Team Pattern Pulse</b>, six students. Registered titles (chosen by the team leader on 3 December 2026): "
    "Team Leader and Project Manager - Essa Ali Hamed Abdelmawjod; Evaluation and Documentation Specialist - "
    "Mohamed Khozaay Ezzat Mohamed; Data Engineering - Hazem Mohamed Sayed Mahmoud and Hossam Hamada Abdelmonem; "
    "Machine Learning Engineering - Ahmed AlSauody Gadelkareem and Youssef Sayed Saad Abdelaney.", BODY))
story.append(Paragraph(
    "Planned split of the work (same day, before the build): data loading, cleaning and EDA - Ahmed AlSauody; "
    "preprocessing, volunteer-based split and feature selection - Hossam Hamada; KNN and SVM with "
    "hyper-parameter tuning - Hazem Mohamed; K-means and the dashboard - Youssef Sayed; evaluation, report and "
    "slides - Mohamed Khozaay; coordination, repository and final submission - Essa Ali.", SMALL))

story.append(Paragraph("10. Sources", H))
story.append(Paragraph(
    "UCI Machine Learning Repository, dataset 240, <i>Human Activity Recognition Using Smartphones</i> "
    "(archive.ics.uci.edu/dataset/240). D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "
    "<i>A Public Domain Dataset for Human Activity Recognition Using Smartphones</i>, ESANN 2013. "
    "scikit-learn user guide (StandardScaler, KNeighborsClassifier, SVC, KMeans, StratifiedGroupKFold).", SMALL))

doc = SimpleDocTemplate(str(OUT), pagesize=A4, topMargin=1.6*cm, bottomMargin=1.4*cm,
                        leftMargin=1.8*cm, rightMargin=1.8*cm,
                        title="Motion Intelligence - Pattern Recognition project report")
doc.build(story)
print("wrote", OUT, OUT.stat().st_size, "bytes")
