"""Evaluate one hyper-parameter setting and append the score to a JSONL file.

Splitting the search into single configurations keeps every run short enough to
survive on a small machine, and makes the search resumable: if a run dies, the
trials that already finished are still on disk.

    python scripts/tune_one.py --algo knn --params '{"n_neighbors": 15, "weights": "distance", "p": 1}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR
from src.data_loader import load_dataset
from src.models import build_pipeline, cv_scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["knn", "svm"])
    ap.add_argument("--params", required=True, help="JSON object of classifier kwargs")
    args = ap.parse_args()
    params = json.loads(args.params)

    train, _ = load_dataset(with_raw=False)
    scores = cv_scores(build_pipeline(args.algo, **params), train.X, train.y,
                       train.subjects)
    row = {"params": params, "cv_f1_macro": scores["f1_macro"],
           "cv_f1_macro_std": scores["f1_macro_std"], "cv_accuracy": scores["accuracy"],
           "fit_seconds": scores["fit_seconds_total"]}
    path = RESULTS_DIR / f"trials_{args.algo}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
