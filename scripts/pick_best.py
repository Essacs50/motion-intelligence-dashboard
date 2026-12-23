"""Pick the best trial for one algorithm and write results/step2_<algo>_tuned.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["knn", "svm"])
    args = ap.parse_args()
    rows = [json.loads(line) for line in
            (RESULTS_DIR / f"trials_{args.algo}.jsonl").read_text().splitlines() if line.strip()]
    best = max(rows, key=lambda r: r["cv_f1_macro"])
    payload = {"best_params": best["params"], "cv_f1_macro": best["cv_f1_macro"],
               "n_trials": len(rows),
               "trials": sorted(rows, key=lambda r: -r["cv_f1_macro"])}
    (RESULTS_DIR / f"step2_{args.algo}_tuned.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"best": best["params"], "cv_f1_macro": best["cv_f1_macro"],
                      "n_trials": len(rows)}))


if __name__ == "__main__":
    main()
