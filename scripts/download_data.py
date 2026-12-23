"""Download and unpack the UCI HAR dataset (61 MB, one time).

    python scripts/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    outer = DATA / "uci_har_outer.zip"
    if not (DATA / "UCI HAR Dataset").exists():
        if not outer.exists():
            print(f"downloading {URL}")
            urllib.request.urlretrieve(URL, outer)
        with zipfile.ZipFile(outer) as zf:
            zf.extractall(DATA)
        inner = DATA / "UCI HAR Dataset.zip"
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(DATA)
    target = DATA / "UCI HAR Dataset"
    if not (target / "train" / "X_train.txt").exists():
        print("unpack failed: train/X_train.txt missing", file=sys.stderr)
        return 1
    print(f"dataset ready at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
