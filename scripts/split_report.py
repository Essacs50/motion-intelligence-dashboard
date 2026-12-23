"""Print how the data is split right now, and the class distribution per split.

    python scripts/split_report.py
    python scripts/split_report.py --json > split.json

Reads the rule from src/split.py, so the table always matches what the models
actually train on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import split as split_rule
from src.config import ACTIVITY_NAMES
from src.data_loader import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="machine readable output")
    args = ap.parse_args()

    train, test = load_dataset(with_raw=False)
    names = [ACTIVITY_NAMES[i] for i in sorted(ACTIVITY_NAMES)]

    rows = []
    for activity, name in zip(sorted(ACTIVITY_NAMES), names):
        tr = int(np.sum(train.y == activity))
        te = int(np.sum(test.y == activity))
        rows.append({
            "activity": name,
            "train_windows": tr,
            "train_pct": round(100 * tr / len(train), 2),
            "test_windows": te,
            "test_pct": round(100 * te / len(test), 2),
        })
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {
        "activity": "TOTAL",
        "train_windows": len(train),
        "train_pct": 100.0,
        "test_windows": len(test),
        "test_pct": 100.0,
    }

    info = {
        "mode": split_rule.SPLIT_MODE,
        "custom_mode": split_rule.CUSTOM_MODE if split_rule.SPLIT_MODE == "custom" else None,
        "train_subjects": sorted(set(train.subjects.tolist())),
        "test_subjects": sorted(set(test.subjects.tolist())),
        "subject_overlap": sorted(set(train.subjects.tolist()) & set(test.subjects.tolist())),
        "train_windows": int(len(train)),
        "test_windows": int(len(test)),
        "train_share_pct": round(100 * len(train) / (len(train) + len(test)), 2),
        "windows_per_volunteer": {
            "train_min": int(pd.Series(train.subjects).value_counts().min()),
            "train_max": int(pd.Series(train.subjects).value_counts().max()),
            "test_min": int(pd.Series(test.subjects).value_counts().min()),
            "test_max": int(pd.Series(test.subjects).value_counts().max()),
        },
        "distribution": rows,
    }

    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    print("=" * 74)
    print(f"SPLIT MODE: {info['mode']}" + (
        f" (custom rule: {info['custom_mode']})" if info["custom_mode"] else " (as published)"))
    print("=" * 74)
    print(f"train volunteers ({len(info['train_subjects'])}): {info['train_subjects']}")
    print(f"test  volunteers ({len(info['test_subjects'])}): {info['test_subjects']}")
    print(f"shared volunteers: {info['subject_overlap'] or 'none - clean split'}")
    print(f"windows per volunteer: train {info['windows_per_volunteer']['train_min']}-"
          f"{info['windows_per_volunteer']['train_max']}, "
          f"test {info['windows_per_volunteer']['test_min']}-{info['windows_per_volunteer']['test_max']}")
    print(f"train windows: {info['train_windows']}  |  test windows: {info['test_windows']}  "
          f"({info['train_share_pct']}% / {round(100 - info['train_share_pct'], 2)}%)")
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
