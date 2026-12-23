"""Plot the SVM C curve from the saved trials (gamma = scale rows only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluation as ev
from src.config import FIGURES_DIR, RESULTS_DIR

rows = [json.loads(line) for line in
        (RESULTS_DIR / "trials_svm.jsonl").read_text().splitlines() if line.strip()]
scale_rows = sorted(
    [{"C": r["params"]["C"], "f1_macro": r["cv_f1_macro"],
      "f1_macro_std": r["cv_f1_macro_std"]}
     for r in rows if r["params"].get("gamma") == "scale"],
    key=lambda r: r["C"])
if scale_rows:
    ev.plot_hyperparameter_curve(scale_rows, "C", "f1_macro",
                                 FIGURES_DIR / "svm_c_curve.png",
                                 xlabel="C (regularisation)",
                                 title="SVM (RBF, gamma=scale): effect of C (grouped 5-fold CV)")
    print(json.dumps(scale_rows))
